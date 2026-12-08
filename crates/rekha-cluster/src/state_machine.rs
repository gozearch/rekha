//! Cluster metadata state machine — applies Raft-committed entries.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use openraft::Entry;
use openraft::EntryPayload;
use openraft::LogId;
use openraft::Snapshot;
use openraft::SnapshotMeta;
use openraft::StorageError;
use openraft::StoredMembership;
use openraft::storage::RaftSnapshotBuilder;
use openraft::storage::RaftStateMachine;
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::placement::ShardId;
use crate::raft_types::{BatchResponse, ClusterOperation, NodeInfo, RaftTypeConfig};
use rekha_storage::Catalog;

/// Trait for engine snapshot/restore, avoiding circular dependency with rekha-engine.
///
/// The snapshot is an *archive*: the engine frames its own collection files
/// around an opaque `state` blob the cluster layer supplies. That keeps the
/// engine from knowing about Raft and keeps this crate from knowing how vectors
/// are stored.
pub trait EngineSnapshotProvider: Send + Sync + 'static {
    /// Encode a snapshot archive containing `state` plus the data of exactly
    /// `collections`.
    ///
    /// The scope is explicit because a snapshot belongs to one consensus group:
    /// a shard group must not ship another shard's data (that would materialize
    /// it on the receiver, defeating placement), and the metadata group holds no
    /// vectors at all.
    ///
    /// Every collection in scope must already have a published generation;
    /// callers run [`EngineSnapshotProvider::checkpoint_all`] first so the
    /// snapshot covers the boundary the log is about to be purged to.
    fn snapshot_bytes(
        &self,
        state: &[u8],
        shard: Option<ShardId>,
        collections: &[uuid::Uuid],
    ) -> Result<Vec<u8>, String>;

    /// Replace local state from an archive, returning the embedded state blob.
    ///
    /// Only the collections the archive contains are replaced; a collection
    /// outside it is left alone, so restoring one shard cannot wipe another.
    fn restore_bytes(&self, shard: Option<ShardId>, archive: &[u8]) -> Result<Vec<u8>, String>;

    /// The state blob embedded in an archive, without restoring anything.
    ///
    /// The receiver checks the archive's group identity with this before the
    /// first write, so a snapshot addressed to the wrong group is refused
    /// rather than half-installed.
    fn snapshot_state(&self, archive: &[u8]) -> Result<Vec<u8>, String>;

    /// Checkpoint every collection in scope, so a snapshot is never behind its
    /// boundary.
    fn checkpoint_all(
        &self,
        shard: Option<ShardId>,
        collections: &[uuid::Uuid],
    ) -> Result<usize, String>;

    /// Record a collection's metadata on this node without opening its data.
    ///
    /// Idempotent. Every node records every collection so it can authorize and
    /// route requests for one it does not hold.
    fn record_collection(
        &self,
        config: &rekha_core::config::CollectionConfig,
        shard: Option<ShardId>,
    ) -> Result<(), String>;

    /// Drop every local partition and on-disk stem for a deleted collection.
    fn drop_collection_all(&self, collection_id: &uuid::Uuid) -> Result<(), String>;

    /// Open a recorded collection's data on this node. Idempotent.
    fn materialize_collection(
        &self,
        collection_id: &uuid::Uuid,
        shard: Option<ShardId>,
    ) -> Result<(), String>;

    /// Remove a collection the log says is gone. Idempotent.
    fn drop_collection(
        &self,
        collection_id: &uuid::Uuid,
        shard: Option<ShardId>,
    ) -> Result<(), String>;

    /// Apply a committed data batch at `index`.
    ///
    /// Must be total: a committed entry cannot be rejected. Everything that can
    /// be refused (dimension, duplicate ids, batch size) is validated by the
    /// leader before the entry is proposed. An error here means this node has
    /// diverged or hit a bug, and the caller marks the node not-ready.
    fn apply_batch(
        &self,
        collection_id: &uuid::Uuid,
        shard: Option<ShardId>,
        ops: &[rekha_core::op::Operation],
        index: u64,
        dimension: usize,
    ) -> Result<(), String>;

    /// Reserve record IDs for an in-flight 2PC transaction.
    fn reserve_tx_ids(
        &self,
        collection_id: &uuid::Uuid,
        shard: Option<ShardId>,
        tx_id: uuid::Uuid,
        ids: &[rekha_core::types::Id],
    ) -> Result<(), String>;

    /// Release record IDs reserved by a 2PC transaction upon commit or abort.
    fn release_tx_ids(
        &self,
        collection_id: &uuid::Uuid,
        shard: Option<ShardId>,
        tx_id: &uuid::Uuid,
    ) -> Result<(), String>;
}

/// Which consensus group this state machine belongs to.
///
/// The role changes what an `AddCollection` entry does and what a snapshot
/// contains, so it is recorded rather than inferred from "has an engine":
/// every group has an engine handle, but only shard groups own vectors.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum GroupRole {
    /// The metadata group: registry, RBAC, placement. Holds no vectors.
    #[default]
    Metadata,
    /// A shard group: holds the data of the collections placed on it.
    Shard(ShardId),
}

/// Whether a catalog error means "the request itself could never succeed".
///
/// These are deterministic verdicts: the same entry applied to the same state
/// yields the same error on every replica, so they are not evidence that this
/// node diverged from the log. Infrastructure failures are, and are handled
/// separately by the callers.
/// An auth command the leader could have refused, not a divergence.
fn is_auth_rejection(e: &rekha_auth::AuthError) -> bool {
    matches!(
        e,
        rekha_auth::AuthError::AlreadyExists
            | rekha_auth::AuthError::UserNotFound
            | rekha_auth::AuthError::RoleNotFound
            | rekha_auth::AuthError::KeyNotFound
            | rekha_auth::AuthError::InvalidArgument(_)
    )
}

/// Staged 2PC transaction payload awaiting a commit or abort decision.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct PreparedTx {
    pub tx_id: Uuid,
    pub collection_id: Uuid,
    pub ops: Vec<rekha_core::op::Operation>,
    pub dimension: usize,
    pub prepared_at_index: u64,
}

/// A committed entry that could not be applied.
///
/// This is deliberately structured rather than a single boolean: an operator
/// needs the group, collection, index and underlying error to decide whether to
/// restart, rebuild, or roll back a deployment. The old `AtomicBool` stored none
/// of that, so the only copy of the reason was the process stderr.
#[derive(Debug, Clone, Serialize)]
pub struct ApplyFailure {
    pub group: String,
    pub role: String,
    pub collection_id: Option<Uuid>,
    pub index: u64,
    pub term: u64,
    pub error: String,
}

/// The shared apply-failure state for every group in this process.
///
/// `failed` is the fast path every request hits. `detail` is written once and
/// read by `/ready` and the REPL. `parking_lot` is used because the apply task
/// and the HTTP handlers are on different Tokio workers.
#[derive(Debug, Default)]
pub struct ApplyFailureState {
    failed: std::sync::atomic::AtomicBool,
    detail: parking_lot::RwLock<Option<ApplyFailure>>,
}

impl ApplyFailureState {
    pub fn new() -> Self {
        Self::default()
    }

    /// Whether any group in this process has failed to apply a committed entry.
    pub fn is_failed(&self) -> bool {
        self.failed.load(std::sync::atomic::Ordering::SeqCst)
    }

    /// The first failure recorded. Kept stable so `/ready` does not flip
    /// between concurrent failures.
    pub fn detail(&self) -> Option<ApplyFailure> {
        self.detail.read().clone()
    }

    /// Record the first failure and make every request path see it.
    pub fn record(&self, failure: ApplyFailure) {
        let mut detail = self.detail.write();
        if detail.is_none() {
            *detail = Some(failure);
        }
        self.failed.store(true, std::sync::atomic::Ordering::SeqCst);
    }
}

#[derive(Clone, Default, Serialize, Deserialize)]
pub struct ClusterStateMachine {
    /// This node's id, used to decide whether a collection is materialized here.
    #[serde(default)]
    pub node_id: u64,
    /// What kind of group this is. See [`GroupRole`].
    #[serde(default)]
    pub role: GroupRole,
    pub nodes: HashMap<u64, NodeInfo>,
    /// In-flight prepared 2PC transactions staged on this shard group.
    #[serde(default)]
    pub prepared_txs: HashMap<Uuid, PreparedTx>,
    /// Set of committed 2PC transactions recorded on the metadata group.
    #[serde(default)]
    pub committed_txs: HashSet<Uuid>,
    pub placements: HashMap<Uuid, ShardId>,
    /// Owner sets that were decided rather than derived.
    ///
    /// Absent for a shard means "derive it from the voter set", which is what
    /// every cluster that has never moved a shard does. A present entry
    /// overrides derivation, because after a move the voter set no longer
    /// determines who holds what.
    ///
    /// Replicated and snapshotted: this is the record, and a node that
    /// recomputed ownership instead of reading it would route to a replica that
    /// does not have the data.
    #[serde(default)]
    pub shard_owners: std::collections::BTreeMap<u32, Vec<u64>>,
    pub last_applied: Option<LogId<u64>>,
    /// The entry currently being applied, so a failure can name its index and
    /// term. Transient; not part of a snapshot.
    #[serde(skip)]
    current_entry: Option<LogId<u64>>,
    pub membership: StoredMembership<u64, u64>,
    #[serde(skip)]
    pub engine: Option<Arc<dyn EngineSnapshotProvider>>,
    #[serde(skip)]
    pub catalog: Option<Arc<dyn Catalog>>,
    /// The auth module. Owns users, keys, roles and permissions in `auth.redb`.
    ///
    /// Skipped in the state-machine copy because it is a live handle, not
    /// state: the snapshot carries an `AuthSnapshot` captured from it.
    #[serde(skip)]
    pub auth: Option<Arc<rekha_auth::AuthService>>,
    /// Where the nodes in `nodes` can be reached, for the components that have
    /// to *talk* to them: the Raft network factory and request forwarding.
    ///
    /// `nodes` is the durable copy that travels in a snapshot; this is the live
    /// one every sender reads. They are written from the same entry, so they
    /// cannot disagree — the same pattern as `placements` and the collection
    /// rows.
    #[serde(skip)]
    pub addresses: Option<crate::identity::PeerDirectory>,
    /// Set when a committed entry could not be applied. A node in this state
    /// must stop answering: continuing would serve a state that disagrees with
    /// the log it claims to have.
    #[serde(skip)]
    pub apply_failure: Option<Arc<ApplyFailureState>>,
    /// Set once this node has the cluster's bootstrap credentials: the
    /// `BootstrapSuperadmin` entry has applied, or a snapshot carrying users
    /// has been installed.
    ///
    /// `/ready` gates on it. Without the gate, a node can report ready between
    /// "the user and key rows exist" and "the role assignment exists", and a
    /// client that waited for readiness still gets a 403 — measured as a
    /// flaking cluster test, not a hypothetical.
    #[serde(skip)]
    pub bootstrap_ready: Option<Arc<std::sync::atomic::AtomicBool>>,
    /// Where this group's snapshots are written and read.
    ///
    /// `None` means the node cannot serve or persist a snapshot. That is a
    /// supported configuration only for a single node with compaction disabled;
    /// a clustered node refuses to start without it (see the CLI).
    #[serde(skip)]
    pub snapshots: Option<Arc<crate::snapshot_store::SnapshotStore>>,
    /// Dynamically managed shard cluster registry, updated when placement changes.
    #[serde(skip)]
    pub shards: Option<Arc<crate::shard::ShardCluster>>,
    /// Directory where `placement.json` is persisted when topology changes.
    #[serde(skip)]
    pub placement_dir: Option<std::path::PathBuf>,
}

impl std::fmt::Debug for ClusterStateMachine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ClusterStateMachine")
            .field("node_id", &self.node_id)
            .field("role", &self.role)
            .field("nodes", &self.nodes)
            .field("placements", &self.placements)
            .field("last_applied", &self.last_applied)
            .field("membership", &self.membership)
            .field("engine", &self.engine.as_ref().map(|_| "..."))
            .field("catalog", &self.catalog.as_ref().map(|_| "..."))
            .finish()
    }
}

impl ClusterStateMachine {
    pub fn new() -> Self {
        Self::default()
    }

    /// A state machine for a shard group on `node_id`.
    pub fn for_shard(node_id: u64, shard: ShardId) -> Self {
        Self {
            node_id,
            role: GroupRole::Shard(shard),
            ..Default::default()
        }
    }

    /// A state machine for the metadata group on `node_id`.
    pub fn for_metadata(node_id: u64) -> Self {
        Self {
            node_id,
            role: GroupRole::Metadata,
            ..Default::default()
        }
    }

    /// The collections whose data belongs in this group's snapshots.
    ///
    /// Empty for the metadata group: its state is the registry, and archiving
    /// vectors there would ship data to nodes that are not replicas of it.
    fn snapshot_scope(&self) -> Vec<Uuid> {
        match self.role {
            GroupRole::Metadata => Vec::new(),
            GroupRole::Shard(_) => self.placements.keys().copied().collect(),
        }
    }

    pub fn set_catalog(&mut self, catalog: Arc<dyn Catalog>) {
        self.catalog = Some(catalog);
    }

    /// Attach the auth module. Required on the metadata group: without it a
    /// committed `Auth` entry is dropped and the node serves stale permissions.
    pub fn set_auth(&mut self, auth: Arc<rekha_auth::AuthService>) {
        self.auth = Some(auth);
    }

    /// Attach the persisted-snapshot store for this group.
    ///
    /// Required in a cluster: without it `build_snapshot` still produces an
    /// archive but has nowhere to keep it, and a follower that falls behind the
    /// purge point can never be repaired.
    pub fn set_snapshot_store(&mut self, store: Arc<crate::snapshot_store::SnapshotStore>) {
        self.snapshots = Some(store);
    }

    /// Attach the dynamic shard cluster registry and placement storage directory.
    pub fn set_shards(
        &mut self,
        shards: Arc<crate::shard::ShardCluster>,
        placement_dir: std::path::PathBuf,
    ) {
        self.shards = Some(shards);
        self.placement_dir = Some(placement_dir);
    }

    /// A stable label for this group, used to reject a snapshot addressed to a
    /// different one.
    pub fn group_label(&self) -> String {
        match self.role {
            GroupRole::Metadata => "metadata".to_string(),
            GroupRole::Shard(shard) => format!("shard:{}", shard.0),
        }
    }

    /// Attach the engine used to produce and restore Raft snapshots.
    ///
    /// Without it `build_snapshot` embeds an empty engine payload, so a
    /// follower that joins after log compaction installs a snapshot with no
    /// records at all and reports a successful catch-up.
    pub fn set_engine(&mut self, engine: Arc<dyn EngineSnapshotProvider>) {
        self.engine = Some(engine);
    }

    /// Share the live address book, so a membership entry that commits can be
    /// used to reach the node it is about.
    pub fn set_addresses(&mut self, addresses: crate::identity::PeerDirectory) {
        self.addresses = Some(addresses);
    }

    /// Share the apply-failure state this state machine raises if a committed
    /// entry cannot be applied, so the HTTP layer can stop answering.
    pub fn set_apply_failure_state(&mut self, state: Arc<ApplyFailureState>) {
        self.apply_failure = Some(state);
    }

    /// Share the flag that means "the cluster's bootstrap credentials are
    /// applied here". `/ready` holds the node back until it is set.
    pub fn set_bootstrap_ready_flag(&mut self, flag: Arc<std::sync::atomic::AtomicBool>) {
        self.bootstrap_ready = Some(flag);
    }

    /// Resume from the boundary a purged log implies.
    ///
    /// openraft replays `[last_applied, committed]` at startup. A state machine
    /// that reports `last_applied = None` therefore asks for the whole log,
    /// including the prefix a snapshot already purged — which openraft then
    /// refuses (`expected index [0, 32), got [20, 31)`) and the node fails to
    /// start.
    ///
    /// The purge point *is* the snapshot boundary: openraft only purges up to
    /// `snapshot.last_log_id - max_in_snapshot_log_to_keep`. Resuming there
    /// says "everything at or below this has already been applied and is
    /// covered by durable state", which is what makes the remaining tail
    /// sufficient.
    ///
    /// The membership is seeded from the placement document rather than the
    /// log because the membership entry lives in the purged prefix. Callers
    /// must pass the voter set the placement says this group has; that
    /// document is the authority a starting node is already validated against.
    pub fn resume_from(
        &mut self,
        last_applied: Option<LogId<u64>>,
        membership: StoredMembership<u64, u64>,
    ) {
        self.last_applied = last_applied;
        self.membership = membership;
    }

    /// Rebuild `placements` from the catalog.
    ///
    /// The map is normally reconstructed by replaying `AddCollection` entries.
    /// After a purge those entries are gone, and an empty map is not benign: a
    /// shard group derives its snapshot scope from it, so the next snapshot
    /// would archive no collections at all and the following purge would delete
    /// the only remaining copy of the data's history.
    ///
    /// The catalog row is written by the same entry that fills this map, so it
    /// is an authoritative source rather than a guess.
    pub fn seed_placements(&mut self, catalog: &dyn Catalog) -> Result<(), String> {
        let rows = catalog
            .list_collections_all()
            .map_err(|e| format!("cannot rebuild placement from the catalog: {e}"))?;
        for row in rows {
            let Some(shard) = row.shard else { continue };
            // A shard group must seed only its own collections: the snapshot
            // scope is derived from this map, and checkpointing a collection
            // this node does not host would fail the snapshot build.
            let belongs = match self.role {
                GroupRole::Metadata => true,
                GroupRole::Shard(own) => shard == own,
            };
            if belongs {
                self.placements.insert(row.config.id, shard);
            }
        }
        Ok(())
    }

    /// Rebuild the address book this machine carries in snapshots.
    ///
    /// `nodes` is what a snapshot ships so a joining node can reach the rest of
    /// the group; `addresses` is the live copy used by the network factory.
    /// After a purge the `AddNode` entries are gone, so the seed is the peer
    /// list the process was started with.
    pub fn seed_nodes(&mut self, peers: impl IntoIterator<Item = (u64, String)>) {
        for (node_id, addr) in peers {
            self.nodes.insert(node_id, NodeInfo { node_id, addr });
        }
    }

    fn mark_bootstrap_ready(&self) {
        if let Some(flag) = &self.bootstrap_ready {
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// Whether a committed entry has failed to apply on this node.
    #[cfg(test)]
    pub fn apply_failed(&self) -> bool {
        self.apply_failure
            .as_ref()
            .is_some_and(|state| state.is_failed())
    }

    fn note_apply_failure(&self, error: impl Into<String>, collection_id: Option<Uuid>) {
        let Some(state) = &self.apply_failure else {
            return;
        };
        let (index, term) = self
            .current_entry
            .map(|entry| (entry.index, entry.leader_id.term))
            .unwrap_or((0, 0));
        state.record(ApplyFailure {
            group: self.group_label(),
            role: match self.role {
                GroupRole::Metadata => "metadata".to_string(),
                GroupRole::Shard(shard) => format!("shard:{}", shard.0),
            },
            collection_id,
            index,
            term,
            error: error.into(),
        });
    }

    pub fn apply_operation(&mut self, op: &ClusterOperation) {
        match op {
            ClusterOperation::AddNode { node_id, addr } => {
                self.nodes.insert(
                    *node_id,
                    NodeInfo {
                        node_id: *node_id,
                        addr: addr.clone(),
                    },
                );
                // The live directory too, or a learner that just joined is still
                // unreachable and its replication never starts.
                if let Some(addresses) = &self.addresses {
                    addresses.insert(*node_id, addr.clone());
                    if let Some(dir) = &self.placement_dir {
                        let _ = addresses.save(dir);
                    }
                }
            }
            ClusterOperation::RemoveNode { node_id } => {
                self.nodes.remove(node_id);
                if let Some(addresses) = &self.addresses {
                    addresses.remove(*node_id);
                    if let Some(dir) = &self.placement_dir {
                        let _ = addresses.save(dir);
                    }
                }
            }
            ClusterOperation::SetShardOwners { shard, owners } => {
                // A malformed table is a programming error in the proposer, not
                // a request that could be retried: every replica has the same
                // entry and would reach the same verdict, and recording it
                // anyway would make routing depend on an impossible
                // configuration. Empty or duplicated owners are refused; the
                // count and membership checks belong to the proposer, which
                // knows the replication factor and the voter set.
                let mut seen = std::collections::HashSet::with_capacity(owners.len());
                if owners.is_empty() || !owners.iter().all(|node| seen.insert(*node)) {
                    tracing::warn!(
                        shard = shard.0,
                        ?owners,
                        "cluster: refused an owner set for shard: empty or containing duplicates"
                    );
                    return;
                }
                self.shard_owners.insert(shard.0, owners.clone());
                if let Some(shards) = &self.shards {
                    let current = shards.placement();
                    if let Ok(updated) = current.with_shard_owners(*shard, owners) {
                        shards.set_placement(Arc::new(updated.clone()));
                        if let Some(dir) = &self.placement_dir {
                            let _ = updated.save(dir);
                        }
                    }
                }
            }
            ClusterOperation::SetVoters { voters } => {
                if let Some(shards) = &self.shards {
                    let current = shards.placement();
                    if let Ok(updated) = current.with_voters(voters.iter().copied()) {
                        shards.set_placement(Arc::new(updated.clone()));
                        if let Some(dir) = &self.placement_dir {
                            let _ = updated.save(dir);
                        }
                    }
                }
            }
            ClusterOperation::AddCollection { config, shard } => {
                // A shard group can replay an `AddCollection` that the metadata
                // group has since deleted. The tombstone is the authority: do
                // not recreate the row, and do not try to materialize it.
                if let Some(catalog) = &self.catalog
                    && catalog
                        .is_collection_tombstoned(&config.id)
                        .unwrap_or(false)
                {
                    tracing::debug!(
                        collection_id = %config.id,
                        "cluster: skipping AddCollection for a deleted collection"
                    );
                    return;
                }
                if let Some(shard) = shard {
                    self.placements.insert(config.id, *shard);
                }
                if let Some(engine) = &self.engine {
                    // Every node records the row: authorization and routing have
                    // to answer for a collection this node does not hold, and a
                    // 404 there would be a lie.
                    if let Err(e) = engine.record_collection(config, *shard) {
                        // A concurrent delete could have landed between the
                        // check above and this write. The tombstone is still the
                        // authority: skip instead of materializing a collection
                        // that no longer exists.
                        if let Some(catalog) = &self.catalog
                            && catalog
                                .is_collection_tombstoned(&config.id)
                                .unwrap_or(false)
                        {
                            tracing::debug!(
                                collection_id = %config.id,
                                "cluster: skipping AddCollection for a collection deleted during apply"
                            );
                            return;
                        }
                        // Not escalated to `apply_failure`: the engine returns a
                        // string, so an application-level refusal cannot be told
                        // apart from a store error here. A missing row is loud
                        // anyway — routing 404s for the collection and the next
                        // snapshot fails when it looks the record up — whereas
                        // treating a refusal as divergence would take down a
                        // healthy node.
                        tracing::warn!(
                            collection_id = %config.id,
                            error = %e,
                            "cluster: failed to record replicated collection"
                        );
                    }
                    // The group that owns the shard opens the data. Comparing
                    // the entry's owners against this node's id was the wrong
                    // test: a node is a replica of some shards and not others,
                    // and the group it applied the entry in already says which.
                    let shard_id = match self.role {
                        GroupRole::Shard(s) => Some(s),
                        GroupRole::Metadata => None,
                    };
                    let owned = match (self.role, *shard) {
                        (GroupRole::Shard(hosted), Some(shard)) => hosted == shard,
                        // No shards or intra-collection sharded: all shard groups hold a partition.
                        (GroupRole::Shard(_), None) => true,
                        (GroupRole::Metadata, _) => false,
                    };
                    if owned && let Err(e) = engine.materialize_collection(&config.id, shard_id) {
                        // The data is this node's responsibility and it could not
                        // be opened. Continuing would serve empty reads from a
                        // replica that is supposed to hold records, and — worse —
                        // take a snapshot that silently omits it, because the
                        // snapshot scope is filtered by what the engine has
                        // loaded. Both are divergence; stop answering.
                        tracing::error!(
                            collection_id = %config.id,
                            error = %e,
                            "cluster: failed to materialize replicated collection"
                        );
                        self.note_apply_failure(
                            format!("failed to materialize collection: {e}"),
                            Some(config.id),
                        );
                    }
                }
            }
            ClusterOperation::Batch { .. } => {
                // Data batches are applied by `apply()` because they need the
                // entry's log index as the dataset sequence. Reaching here means
                // a call path dropped the sequence, which would make the apply
                // non-idempotent and the snapshot boundary meaningless.
                tracing::error!(
                    "cluster: a Batch operation reached apply_operation without a log index; \
                     refusing to apply it blind"
                );
                self.note_apply_failure(
                    "a Batch operation reached apply_operation without a log index",
                    None,
                );
            }
            ClusterOperation::CommitTx { tx_id, .. } => {
                self.committed_txs.insert(*tx_id);
                if let Some(shards) = &self.shards {
                    shards.mark_tx_committed(*tx_id);
                }
            }
            ClusterOperation::AbortTx { tx_id } => {
                self.committed_txs.remove(tx_id);
                if let Some(shards) = &self.shards {
                    shards.mark_tx_aborted(tx_id);
                }
            }
            ClusterOperation::PrepareBatch { .. }
            | ClusterOperation::CommitBatch { .. }
            | ClusterOperation::AbortBatch { .. } => {
                tracing::error!(
                    "cluster: a 2PC batch operation reached apply_operation without a log index; \
                     refusing to apply it blind"
                );
                self.note_apply_failure(
                    "a 2PC batch operation reached apply_operation without a log index",
                    None,
                );
            }
            ClusterOperation::CreateTenant { name } => {
                if let Some(catalog) = &self.catalog
                    && let Err(e) = catalog.create_tenant(name)
                    && !matches!(e, rekha_storage::CatalogError::AlreadyExists)
                {
                    // A duplicate is the expected replay; anything else means the
                    // node's catalog did not take a committed entry, and serving
                    // from it would report a namespace that half the cluster
                    // cannot see.
                    tracing::error!(tenant = %name, error = %e, "cluster: failed to create tenant");
                    self.note_apply_failure(format!("failed to create tenant `{name}`: {e}"), None);
                }
            }
            ClusterOperation::CreateDatabase { tenant, name } => {
                if let Some(catalog) = &self.catalog
                    && let Err(e) = catalog.create_database(tenant, name)
                    && !matches!(e, rekha_storage::CatalogError::AlreadyExists)
                {
                    tracing::error!(tenant = %tenant, database = %name, error = %e, "cluster: failed to create database");
                    self.note_apply_failure(
                        format!("failed to create database `{tenant}/{name}`: {e}"),
                        None,
                    );
                }
            }
            ClusterOperation::RemoveCollection { collection_id } => {
                self.placements.remove(collection_id);
                // Write the tombstone before dropping the partitions. Every
                // replica shares this catalog, so this is the durable marker
                // that makes a shard group's replay of the collection's old
                // `AddCollection` and `Batch` entries a no-op.
                let deleted_at = self.current_entry.map(|entry| entry.index).unwrap_or(0);
                if let Some(catalog) = &self.catalog
                    && let Err(e) = catalog.tombstone_collection(collection_id, deleted_at)
                {
                    tracing::error!(
                        collection_id = %collection_id,
                        error = %e,
                        "cluster: failed to tombstone collection"
                    );
                    self.note_apply_failure(
                        format!("failed to tombstone collection: {e}"),
                        Some(*collection_id),
                    );
                }
                if let Some(engine) = &self.engine
                    && let Err(e) = engine.drop_collection_all(collection_id)
                {
                    tracing::warn!(
                        collection_id = %collection_id,
                        error = %e,
                        "cluster: failed to drop replicated collection"
                    );
                }
                if let Some(shards) = &self.shards {
                    shards.forget_collection(*collection_id);
                }
            }
            ClusterOperation::Auth(command) => {
                let Some(auth) = &self.auth else {
                    tracing::error!("cluster: auth entry applied without an auth store");
                    self.note_apply_failure("auth entry applied without an auth store", None);
                    return;
                };
                match auth.apply(command) {
                    Ok(()) => {
                        if matches!(command, rekha_auth::AuthCommand::BootstrapAdmin { .. }) {
                            self.mark_bootstrap_ready();
                        }
                    }
                    // Application-level rejections (an already-existing row, a
                    // key that was already revoked) are the leader's call to
                    // make, not divergence. A store error is divergence.
                    Err(e) if is_auth_rejection(&e) => {
                        tracing::warn!(error = %e, "cluster: auth command was rejected");
                    }
                    Err(e) => {
                        tracing::error!(error = %e, "cluster: auth command did not apply");
                        self.note_apply_failure(format!("auth command did not apply: {e}"), None);
                    }
                }
            }
        }
    }
}

pub struct ClusterSnapshotBuilder {
    sm: ClusterStateMachine,
}

/// Assemble a snapshot from a state machine and its engine.
///
/// Shared by the builder and `get_current_snapshot` so there is one definition
/// of what a snapshot contains.
// The error type belongs to openraft and cannot be boxed without diverging from
// the trait signatures this feeds.
#[allow(clippy::result_large_err)]
/// What a snapshot's state blob contains.
///
/// The state machine alone is not enough for a node that joins after log
/// compaction: it carries the placement map but not the catalog, and routing
/// reads a collection's row while authorization reads the caller's role. A
/// metadata snapshot therefore carries the registry beside the machine; a shard
/// snapshot carries `None`, because the engine rebuilds its own collections'
/// rows from the archive.
#[derive(Serialize, Deserialize)]
struct SnapshotPayload {
    machine: ClusterStateMachine,
    #[serde(default)]
    registry: Option<crate::registry::RegistrySnapshot>,
    /// Users, keys, roles and permissions. Metadata group only.
    #[serde(default)]
    auth: Option<rekha_auth::AuthSnapshot>,
}

/// A snapshot's meta and its bytes, as produced by the builder.
type BuiltSnapshot = (SnapshotMeta<u64, u64>, Vec<u8>);

/// Build a snapshot archive, returning its meta and bytes.
///
/// Does not persist. Persisting is the caller's decision because the two cases
/// differ: openraft's builder must persist (otherwise the archive cannot be
/// served later), while `get_current_snapshot` may be producing one on demand
/// for an embedder that has no store at all.
///
/// This is blocking: it checkpoints every collection in scope and reads every
/// segment. Callers run it on a worker that can afford to block, and it is
/// bounded by the snapshot policy interval.
// The error type is `openraft::StorageError`, imposed by the `RaftSnapshotBuilder`
// impl this feeds; boxing it here would only have to be unboxed one line later.
#[allow(clippy::result_large_err)]
fn assemble_archive(sm: &ClusterStateMachine) -> Result<BuiltSnapshot, StorageError<u64>> {
    // Capture the boundary FIRST. The state machine is a clone, but the engine
    // sits behind an `Arc` and applies keep running while the archive is built.
    // A snapshot ahead of its boundary is harmless — replay re-applies those
    // entries and apply is idempotent — but a snapshot behind its boundary is
    // silent loss, because the missing entries may already have been purged.
    let boundary = sm.last_applied;

    let engine = sm.engine.clone().ok_or_else(|| StorageError::IO {
        source: openraft::StorageIOError::read(&std::io::Error::other(
            "cannot build a snapshot without an engine: the collection data is not held in \
             this state machine",
        )),
    })?;

    // The archive is a copy of each collection's checkpoint generation, so the
    // generations must cover the boundary before the archive exists. openraft
    // purges the log up to `last_log_id`; a stale generation would leave the
    // receiver needing entries that no longer exist.
    let scope = sm.snapshot_scope();
    let shard_id = match sm.role {
        GroupRole::Shard(s) => Some(s),
        GroupRole::Metadata => None,
    };
    engine
        .checkpoint_all(shard_id, &scope)
        .map_err(|e| StorageError::IO {
            source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                "checkpoint before snapshot failed: {e}"
            ))),
        })?;

    // Only the metadata group owns the registry. Capturing it for a shard group
    // would ship user records to a node that only needs vectors.
    let registry = match (sm.role, sm.catalog.as_ref()) {
        (GroupRole::Metadata, Some(catalog)) => Some(
            crate::registry::RegistrySnapshot::capture(catalog.as_ref()).map_err(|e| {
                StorageError::IO {
                    source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                        "cannot capture the registry for a snapshot: {e}"
                    ))),
                }
            })?,
        ),
        _ => None,
    };

    // Auth state is owned by its own store. Only the metadata group carries it
    // for the same reason as the registry: a shard node needs vectors, not
    // users.
    let auth = match (sm.role, sm.auth.as_ref()) {
        (GroupRole::Metadata, Some(auth)) => {
            Some(auth.snapshot().map_err(|e| StorageError::IO {
                source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                    "cannot capture auth state for a snapshot: {e}"
                ))),
            })?)
        }
        _ => None,
    };

    let state = bincode::serialize(&SnapshotPayload {
        machine: sm.clone(),
        registry,
        auth,
    })
    .map_err(|e| StorageError::IO {
        source: openraft::StorageIOError::read(&std::io::Error::other(format!(
            "cluster snapshot serialize failed: {e}"
        ))),
    })?;

    let archive = engine
        .snapshot_bytes(&state, shard_id, &scope)
        .map_err(|e| StorageError::IO {
            source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                "engine snapshot failed: {e}"
            ))),
        })?;

    let meta = SnapshotMeta {
        last_log_id: boundary,
        last_membership: sm.membership.clone(),
        snapshot_id: format!(
            "{}-{}",
            boundary.map(|id| id.index).unwrap_or(0),
            uuid::Uuid::new_v4()
        ),
    };

    Ok((meta, archive))
}

/// Persist a built snapshot in this group's store.
///
/// The builder persists before returning. openraft drops the returned reader as
/// soon as it has read the meta, so a snapshot that only exists in a return value
/// is gone by the time a follower asks for one — and a follower that asks is by
/// definition the one that cannot catch up any other way.
///
/// This also carries the invariant the rest of the recovery path depends on:
/// openraft purges only after a build succeeds, so **a purged log implies a
/// persisted snapshot**. If publishing fails, the build fails, and nothing is
/// purged.
#[allow(clippy::result_large_err)]
fn persist_snapshot(
    sm: &ClusterStateMachine,
    meta: &SnapshotMeta<u64, u64>,
    archive: &[u8],
) -> Result<(), StorageError<u64>> {
    let store = sm.snapshots.as_ref().ok_or_else(|| StorageError::IO {
        source: openraft::StorageIOError::write(&std::io::Error::other(
            "no snapshot store is attached: this node can build a snapshot but has nowhere \
             to keep it, so a follower that falls behind could never be repaired",
        )),
    })?;
    store.publish(meta, archive).map_err(|e| StorageError::IO {
        source: openraft::StorageIOError::write(&std::io::Error::other(format!(
            "publishing the snapshot failed: {e}"
        ))),
    })?;
    // Retention is best-effort: the snapshot that was just published is the one
    // the cluster needs, and failing to delete an old one must not fail it.
    if let Err(e) = store.prune(crate::snapshot_store::KEEP) {
        tracing::warn!(error = %e, "cluster: pruning old snapshots failed");
    }
    Ok(())
}

impl RaftSnapshotBuilder<RaftTypeConfig> for ClusterSnapshotBuilder {
    async fn build_snapshot(&mut self) -> Result<Snapshot<RaftTypeConfig>, StorageError<u64>> {
        let (meta, archive) = assemble_archive(&self.sm)?;
        persist_snapshot(&self.sm, &meta, &archive)?;
        Ok(Snapshot {
            meta,
            snapshot: Box::new(std::io::Cursor::new(archive)),
        })
    }
}

fn apply_failure_error(log_id: LogId<u64>) -> StorageError<u64> {
    StorageError::IO {
        source: openraft::StorageIOError::write(&std::io::Error::other(format!(
            "a committed entry at index {} (term {}) could not be applied; \
             this state machine stopped to avoid serving divergent data",
            log_id.index, log_id.leader_id.term
        ))),
    }
}

impl RaftStateMachine<RaftTypeConfig> for ClusterStateMachine {
    type SnapshotBuilder = ClusterSnapshotBuilder;

    async fn applied_state(
        &mut self,
    ) -> Result<(Option<LogId<u64>>, StoredMembership<u64, u64>), StorageError<u64>> {
        Ok((self.last_applied, self.membership.clone()))
    }

    async fn apply<I>(&mut self, entries: I) -> Result<Vec<String>, StorageError<u64>>
    where
        I: IntoIterator<Item = Entry<RaftTypeConfig>> + Send,
        I::IntoIter: Send,
    {
        let mut responses = Vec::new();
        for entry in entries {
            self.current_entry = Some(entry.log_id);

            match &entry.payload {
                EntryPayload::Normal(ClusterOperation::Batch {
                    collection_id,
                    ops,
                    dimension,
                }) => {
                    // The log index is the dataset sequence. Applying with it
                    // means a replayed entry is idempotent and a snapshot's
                    // boundary is the same number on every node.
                    let index = entry.log_id.index;
                    let outcome = match self.engine.clone() {
                        Some(engine) => {
                            // Applying a batch drains the brute-force buffer into
                            // the HNSW graph, which is CPU-bound and can hold a
                            // worker for a long time. Raft's apply task shares
                            // the runtime with the heartbeat task, so doing that
                            // here would let a large batch delay heartbeats and
                            // trigger an election under load — the same failure
                            // the HTTP write path already offloads with
                            // `spawn_blocking`. `apply_batch` must stay total and
                            // ordered, so the next entry still waits for this
                            // one to finish.
                            let collection_id = *collection_id;
                            let ops: Arc<[rekha_core::op::Operation]> = Arc::from(ops.as_slice());
                            let dimension = *dimension;
                            let shard_id = match self.role {
                                GroupRole::Shard(s) => Some(s),
                                GroupRole::Metadata => None,
                            };
                            match tokio::task::spawn_blocking(move || {
                                engine.apply_batch(&collection_id, shard_id, &ops, index, dimension)
                            })
                            .await
                            {
                                Ok(result) => result,
                                Err(join) => {
                                    Err(format!("apply worker for {collection_id} failed: {join}"))
                                }
                            }
                        }
                        None => Err(format!(
                            "no engine is attached, so a batch for {collection_id} cannot be applied"
                        )),
                    };
                    let response = match outcome {
                        Ok(()) => BatchResponse::ok(ops.len(), index),
                        Err(e) => {
                            // A committed entry must apply. If this node cannot,
                            // it has diverged or hit a bug; serving on would
                            // advertise a log it did not honour. The failure is
                            // also reported in the response, so the client that
                            // wrote it is told rather than only the next reader
                            // of /ready.
                            tracing::error!(
                                collection_id = %collection_id,
                                index,
                                error = %e,
                                "cluster: FAILED to apply committed batch; stopping this node"
                            );
                            self.note_apply_failure(e.clone(), Some(*collection_id));
                            return Err(apply_failure_error(entry.log_id));
                        }
                    };
                    responses.push(serde_json::to_string(&response).unwrap_or_else(|e| {
                        format!("{{\"applied\":0,\"seq\":{index},\"error\":\"{e}\"}}")
                    }));
                }
                EntryPayload::Normal(ClusterOperation::PrepareBatch {
                    tx_id,
                    collection_id,
                    ops,
                    dimension,
                }) => {
                    let index = entry.log_id.index;
                    let ids: Vec<rekha_core::types::Id> =
                        ops.iter().map(|o| o.id().to_string()).collect();
                    let shard_id = match self.role {
                        GroupRole::Shard(s) => Some(s),
                        GroupRole::Metadata => None,
                    };
                    if let Some(engine) = &self.engine {
                        let _ = engine.reserve_tx_ids(collection_id, shard_id, *tx_id, &ids);
                    }
                    self.prepared_txs.insert(
                        *tx_id,
                        PreparedTx {
                            tx_id: *tx_id,
                            collection_id: *collection_id,
                            ops: ops.clone(),
                            dimension: *dimension,
                            prepared_at_index: index,
                        },
                    );
                    let response = BatchResponse::ok(ops.len(), index);
                    responses.push(serde_json::to_string(&response).unwrap_or_else(|e| {
                        format!("{{\"applied\":0,\"seq\":{index},\"error\":\"{e}\"}}")
                    }));
                }
                EntryPayload::Normal(ClusterOperation::CommitBatch { tx_id }) => {
                    let index = entry.log_id.index;
                    let shard_id = match self.role {
                        GroupRole::Shard(s) => Some(s),
                        GroupRole::Metadata => None,
                    };
                    if let Some(tx) = self.prepared_txs.remove(tx_id) {
                        if let Some(engine) = &self.engine {
                            let _ = engine.release_tx_ids(&tx.collection_id, shard_id, tx_id);
                        }
                        let outcome = match self.engine.clone() {
                            Some(engine) => {
                                let collection_id = tx.collection_id;
                                let ops: Arc<[rekha_core::op::Operation]> =
                                    Arc::from(tx.ops.as_slice());
                                let dimension = tx.dimension;
                                match tokio::task::spawn_blocking(move || {
                                    engine.apply_batch(
                                        &collection_id,
                                        shard_id,
                                        &ops,
                                        index,
                                        dimension,
                                    )
                                })
                                .await
                                {
                                    Ok(result) => result,
                                    Err(join) => Err(format!(
                                        "apply worker for 2PC commit {tx_id} failed: {join}"
                                    )),
                                }
                            }
                            None => Err(format!(
                                "no engine attached, cannot commit 2PC batch {tx_id}"
                            )),
                        };
                        let response = match outcome {
                            Ok(()) => BatchResponse::ok(tx.ops.len(), index),
                            Err(e) => {
                                tracing::error!(
                                    tx_id = %tx_id,
                                    index,
                                    error = %e,
                                    "cluster: FAILED to apply committed 2PC batch; stopping this node"
                                );
                                self.note_apply_failure(e.clone(), Some(tx.collection_id));
                                return Err(apply_failure_error(entry.log_id));
                            }
                        };
                        responses.push(serde_json::to_string(&response).unwrap_or_else(|e| {
                            format!("{{\"applied\":0,\"seq\":{index},\"error\":\"{e}\"}}")
                        }));
                    } else {
                        // Idempotent commit: already applied or unknown
                        let response = BatchResponse::ok(0, index);
                        responses.push(serde_json::to_string(&response).unwrap_or_else(|e| {
                            format!("{{\"applied\":0,\"seq\":{index},\"error\":\"{e}\"}}")
                        }));
                    }
                }
                EntryPayload::Normal(ClusterOperation::AbortBatch { tx_id }) => {
                    let index = entry.log_id.index;
                    let shard_id = match self.role {
                        GroupRole::Shard(s) => Some(s),
                        GroupRole::Metadata => None,
                    };
                    if let Some(tx) = self.prepared_txs.remove(tx_id)
                        && let Some(engine) = &self.engine
                    {
                        let _ = engine.release_tx_ids(&tx.collection_id, shard_id, tx_id);
                    }
                    let response = BatchResponse::ok(0, index);
                    responses.push(serde_json::to_string(&response).unwrap_or_else(|e| {
                        format!("{{\"applied\":0,\"seq\":{index},\"error\":\"{e}\"}}")
                    }));
                }
                EntryPayload::Normal(op) => {
                    self.apply_operation(op);
                    responses.push(format!("applied: {:?}", op));
                }
                EntryPayload::Membership(m) => {
                    self.membership = StoredMembership::new(Some(entry.log_id), m.clone());
                    responses.push(format!("membership: {:?}", m));
                }
                EntryPayload::Blank => {
                    responses.push("blank".to_string());
                }
            }

            // `apply_operation` records failures without returning a Result
            // (it is called from several places). If it raised one, the node
            // must stop before claiming this index was applied.
            if self
                .apply_failure
                .as_ref()
                .is_some_and(|state| state.is_failed())
            {
                return Err(apply_failure_error(entry.log_id));
            }
            self.last_applied = Some(entry.log_id);
            self.current_entry = None;
        }
        Ok(responses)
    }

    async fn get_snapshot_builder(&mut self) -> Self::SnapshotBuilder {
        ClusterSnapshotBuilder { sm: self.clone() }
    }

    async fn begin_receiving_snapshot(
        &mut self,
    ) -> Result<Box<std::io::Cursor<Vec<u8>>>, StorageError<u64>> {
        Ok(Box::new(std::io::Cursor::new(Vec::new())))
    }

    async fn install_snapshot(
        &mut self,
        meta: &SnapshotMeta<u64, u64>,
        snapshot: Box<std::io::Cursor<Vec<u8>>>,
    ) -> Result<(), StorageError<u64>> {
        let data = snapshot.into_inner();

        let engine = self.engine.clone().ok_or_else(|| StorageError::IO {
            source: openraft::StorageIOError::read(&std::io::Error::other(
                "cannot install a snapshot without an engine",
            )),
        })?;

        // Decide what this archive is before writing any of it. A metadata
        // snapshot and a shard snapshot are both `SnapshotPayload`s to bincode,
        // so without this check an archive addressed to the wrong group would
        // deserialize cleanly and replace this group's state with the registry —
        // a successful install of the wrong data, which no later validation can
        // detect. The header carries the producing machine's role, so peeking at
        // it is enough and costs no writes.
        let state_blob = engine.snapshot_state(&data).map_err(|e| StorageError::IO {
            source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                "the snapshot archive is unreadable: {e}"
            ))),
        })?;
        let incoming: SnapshotPayload =
            bincode::deserialize(&state_blob).map_err(|e| StorageError::IO {
                source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                    "the snapshot's state blob is unreadable: {e}"
                ))),
            })?;
        if incoming.machine.role != self.role {
            let found = match incoming.machine.role {
                GroupRole::Metadata => "metadata".to_string(),
                GroupRole::Shard(shard) => format!("shard:{}", shard.0),
            };
            return Err(StorageError::IO {
                source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                    "refusing to install a `{found}` snapshot into `{}`: the groups hold \
                     different state, and installing it would replace this one",
                    self.group_label()
                ))),
            });
        }

        // Restore the engine first. If it fails, this node's metadata is left
        // untouched rather than describing collections whose data did not land.
        let shard_id = match self.role {
            GroupRole::Shard(s) => Some(s),
            GroupRole::Metadata => None,
        };
        let state = engine
            .restore_bytes(shard_id, &data)
            .map_err(|e| StorageError::IO {
                source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                    "engine restore failed: {e}"
                ))),
            })?;

        let restored: SnapshotPayload =
            bincode::deserialize(&state).map_err(|e| StorageError::IO {
                source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                    "cluster snapshot deserialize failed: {e}"
                ))),
            })?;

        // Keep this node's handles: `#[serde(skip)]` means the deserialised copy
        // has none of them, and dropping the live ones would detach the state
        // machine from the engine it just restored into.
        let engine_handle = self.engine.clone();
        let catalog = self.catalog.clone();
        let addresses = self.addresses.clone();
        // Readiness is a property of *this process*, not of the snapshot. A node
        // that had already failed to apply a committed entry must not become
        // ready just because it installed one: the snapshot cannot prove the
        // divergence that raised the flag is gone. Preserving it keeps the
        // failure visible until an operator restarts the node.
        let apply_failure = self.apply_failure.clone();
        let bootstrap_ready = self.bootstrap_ready.clone();
        let snapshots = self.snapshots.clone();

        // The registry first, through the *local* handle. A node that joins from
        // a snapshot has none of these rows, and until they are written it can
        // route nothing and authorize nobody.
        if let (Some(registry), Some(catalog)) = (&restored.registry, catalog.as_ref()) {
            registry
                .restore(catalog.as_ref())
                .map_err(|e| StorageError::IO {
                    source: openraft::StorageIOError::write(&std::io::Error::other(format!(
                        "installing a snapshot could not rebuild the catalog: {e}"
                    ))),
                })?;
            // A snapshot may supersede the bootstrap entry, so the flag cannot
            // come from replay alone. The restored registry is the evidence.
            if !registry.users.is_empty() {
                self.mark_bootstrap_ready();
            }
        }

        // Auth state is a separate store. Restore it before the machine state
        // is installed, so a node that joins from a snapshot can authenticate
        // the first request it receives.
        if let (Some(snapshot), Some(auth)) = (&restored.auth, self.auth.as_ref()) {
            auth.restore(snapshot).map_err(|e| StorageError::IO {
                source: openraft::StorageIOError::write(&std::io::Error::other(format!(
                    "installing a snapshot could not rebuild auth state: {e}"
                ))),
            })?;
            if !snapshot.users.is_empty() {
                self.mark_bootstrap_ready();
            }
        }
        let restored = restored.machine;

        // The snapshot's node set is the authority for where nodes live: an
        // address learned from an entry the snapshot supersedes must go, not
        // linger and shadow it.
        if let Some(addresses) = &addresses {
            addresses.replace_all(
                restored
                    .nodes
                    .iter()
                    .map(|(id, info)| (*id, info.addr.clone())),
            );
        }

        *self = restored;
        self.engine = engine_handle;
        self.catalog = catalog;
        self.addresses = addresses;
        self.apply_failure = apply_failure;
        self.bootstrap_ready = bootstrap_ready;
        self.snapshots = snapshots;

        self.last_applied = meta.last_log_id;
        self.membership = meta.last_membership.clone();

        // Keep the snapshot this node just installed. A node that received one
        // is now a source for the next node that needs one; without this, every
        // recovery would have to go back to the same leader.
        if let Some(store) = self.snapshots.clone() {
            match store.publish(meta, &data) {
                Ok(_) => {
                    if let Err(e) = store.prune(crate::snapshot_store::KEEP) {
                        tracing::warn!(error = %e, "cluster: pruning old snapshots failed");
                    }
                }
                // The install itself succeeded, so this is not a reason to fail
                // it: the state is in memory and durable. It only means this
                // node cannot yet hand the snapshot to someone else.
                Err(e) => tracing::warn!(
                    error = %e,
                    "cluster: installed a snapshot but could not persist it for later transfers"
                ),
            }
        }

        Ok(())
    }

    async fn get_current_snapshot(
        &mut self,
    ) -> Result<Option<Snapshot<RaftTypeConfig>>, StorageError<u64>> {
        // Serve what was persisted when there is one. That is the cheap and
        // common path: the builder persists, so a node that has ever taken a
        // snapshot answers from disk without rebuilding anything.
        if let Some(store) = self.snapshots.clone() {
            match store.read_current() {
                Ok(Some((meta, data))) => {
                    return Ok(Some(Snapshot {
                        meta,
                        snapshot: Box::new(std::io::Cursor::new(data)),
                    }));
                }
                Ok(None) => {}
                // Corruption is not absence. Reporting `None` here would tell
                // openraft "this node has no snapshot", which is the same answer
                // a healthy node that has not built one gives, and would hide a
                // disk problem behind a topology behaviour.
                Err(e) => {
                    return Err(StorageError::IO {
                        source: openraft::StorageIOError::read(&std::io::Error::other(format!(
                            "the snapshot store is unreadable: {e}"
                        ))),
                    });
                }
            }
        }

        // Nothing applied means nothing to snapshot. This is also the call
        // `Raft::new` makes while initialising, before any entry has been
        // replayed: answering `None` there costs nothing, while building an
        // archive would checkpoint every collection before the process accepts a
        // request — on every restart.
        if self.last_applied.is_none() {
            return Ok(None);
        }

        // Nothing persisted, but this node has applied state: build one now.
        //
        // Returning `None` here is not a deferral. openraft treats "no snapshot"
        // as a storage error and *ends* that replica's replication stream, so the
        // replica it was trying to repair stops making progress — observed as a
        // learner that never catches up while `add_learner(blocking)` waits
        // forever. Producing an archive is expensive, but it is the only answer
        // that lets the replica recover.
        //
        // This blocks the apply worker for the duration of the checkpoint and the
        // archive. That is acceptable because it only happens when no archive
        // exists at all; once one does, the branch above serves it from disk.
        let (meta, archive) = assemble_archive(self)?;
        if let Some(store) = self.snapshots.clone()
            && let Err(e) = store.publish(&meta, &archive)
        {
            // The snapshot is still valid for this transfer; failing to keep a
            // copy only means the next request builds another one.
            tracing::warn!(error = %e, "cluster: could not persist the on-demand snapshot");
        }
        Ok(Some(Snapshot {
            meta,
            snapshot: Box::new(std::io::Cursor::new(archive)),
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::snapshot_store::SnapshotStore;
    use openraft::CommittedLeaderId;

    fn make_log_id(index: u64) -> LogId<u64> {
        LogId::new(CommittedLeaderId::new(1, 0), index)
    }

    #[test]
    fn test_apply_add_node() {
        let mut sm = ClusterStateMachine::new();
        let op = ClusterOperation::AddNode {
            node_id: 1,
            addr: "127.0.0.1:8001".into(),
        };
        sm.apply_operation(&op);
        assert_eq!(sm.nodes.len(), 1);
        assert_eq!(sm.nodes[&1].addr, "127.0.0.1:8001");
    }

    #[test]
    fn test_apply_remove_node() {
        let mut sm = ClusterStateMachine::new();
        sm.apply_operation(&ClusterOperation::AddNode {
            node_id: 1,
            addr: "127.0.0.1:8001".into(),
        });
        sm.apply_operation(&ClusterOperation::RemoveNode { node_id: 1 });
        assert!(sm.nodes.is_empty());
    }

    /// A committed request the application rejects is not divergence.
    ///
    /// Every replica has the same state and reaches the same verdict, so the
    /// node has not lost an entry. Treating it as divergence made a single
    /// RBAC call referencing an unknown user or role mark the whole cluster
    /// not-ready until restart.
    #[tokio::test]
    async fn a_rejected_rbac_write_does_not_take_the_node_out_of_service() {
        let mut sm = ClusterStateMachine::for_metadata(1);
        let auth = Arc::new(rekha_auth::AuthService::in_memory(Vec::new()));
        sm.set_auth(auth);
        sm.set_apply_failure_state(Arc::new(ApplyFailureState::new()));

        // A key that does not exist.
        sm.apply_operation(&ClusterOperation::Auth(
            rekha_auth::AuthCommand::DeleteKey {
                key_id: "nobody".into(),
            },
        ));
        assert!(
            !sm.apply_failed(),
            "a user-input rejection must not mark the node not-ready"
        );

        // A permission on a role that does not exist.
        sm.apply_operation(&ClusterOperation::Auth(
            rekha_auth::AuthCommand::AddPermission {
                role_id: "no-such-role".into(),
                permission: rekha_core::auth::Permission {
                    id: "p1".into(),
                    action: "collection.read".into(),
                    tenant: None,
                    database: None,
                },
            },
        ));
        assert!(
            !sm.apply_failed(),
            "a role-input rejection must not mark the node not-ready"
        );
    }

    /// A data collection this node owns but cannot open is divergence.
    ///
    /// The snapshot scope is filtered by what the engine has loaded, so a
    /// collection missing from that map is silently omitted from the next
    /// archive while the snapshot still claims to cover its boundary. Reads from
    /// such a node return empty for records it is supposed to hold. Neither is a
    /// transient, so the node stops answering instead.
    #[tokio::test]
    async fn a_collection_this_node_cannot_open_marks_it_not_ready() {
        let provider = Arc::new(RecordingProvider::default());
        provider.fail_materialize();

        let mut sm = ClusterStateMachine::for_shard(1, ShardId(0));
        sm.set_engine(provider.clone());
        sm.set_apply_failure_state(Arc::new(ApplyFailureState::new()));

        let mut config = rekha_core::config::CollectionConfig::new(
            "broken".into(),
            3,
            rekha_core::types::Distance::L2,
        );
        config.id = Uuid::new_v4();
        sm.apply_operation(&ClusterOperation::AddCollection {
            config,
            shard: Some(ShardId(0)),
        });

        assert!(
            sm.apply_failed(),
            "a replica that cannot open data it owns must stop reporting readiness"
        );
    }

    #[test]
    fn test_apply_add_collection() {
        let mut sm = ClusterStateMachine::new();
        let cid = Uuid::new_v4();
        let mut config = rekha_core::config::CollectionConfig::new(
            "test".into(),
            128,
            rekha_core::types::Distance::L2,
        );
        config.id = cid;
        sm.apply_operation(&ClusterOperation::AddCollection {
            config,
            shard: Some(ShardId(7)),
        });
        assert_eq!(sm.placements[&cid], ShardId(7));
    }

    #[tokio::test]
    async fn test_apply_entries() {
        let mut sm = ClusterStateMachine::new();

        let op = ClusterOperation::AddNode {
            node_id: 1,
            addr: "127.0.0.1:8001".into(),
        };

        let entries = vec![Entry {
            log_id: make_log_id(0),
            payload: EntryPayload::Normal(op),
        }];

        let responses = sm.apply(entries).await.unwrap();
        assert_eq!(responses.len(), 1);
        assert!(responses[0].contains("applied"));
        assert_eq!(sm.nodes.len(), 1);
        assert_eq!(sm.last_applied, Some(make_log_id(0)));
    }

    /// A provider that records the order of snapshot operations and behaves
    /// like an identity codec, so the state machine's own logic is what is
    /// under test rather than the engine's archive format.
    #[derive(Default)]
    struct RecordingProvider {
        events: std::sync::Mutex<Vec<&'static str>>,
        fail_checkpoint: std::sync::atomic::AtomicBool,
        fail_apply: std::sync::atomic::AtomicBool,
        slow_apply: std::sync::atomic::AtomicBool,
        fail_materialize: std::sync::atomic::AtomicBool,
    }

    impl RecordingProvider {
        fn events(&self) -> Vec<&'static str> {
            self.events.lock().unwrap().clone()
        }
        fn fail_checkpoint(&self) {
            self.fail_checkpoint
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        fn fail_apply(&self) {
            self.fail_apply
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        fn slow_apply(&self) {
            self.slow_apply
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        fn fail_materialize(&self) {
            self.fail_materialize
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl EngineSnapshotProvider for RecordingProvider {
        fn snapshot_bytes(
            &self,
            state: &[u8],
            _shard: Option<ShardId>,
            _collections: &[uuid::Uuid],
        ) -> Result<Vec<u8>, String> {
            self.events.lock().unwrap().push("snapshot_bytes");
            Ok(state.to_vec())
        }
        fn restore_bytes(
            &self,
            _shard: Option<ShardId>,
            archive: &[u8],
        ) -> Result<Vec<u8>, String> {
            self.events.lock().unwrap().push("restore_bytes");
            Ok(archive.to_vec())
        }
        fn snapshot_state(&self, archive: &[u8]) -> Result<Vec<u8>, String> {
            Ok(archive.to_vec())
        }
        fn checkpoint_all(
            &self,
            _shard: Option<ShardId>,
            _collections: &[uuid::Uuid],
        ) -> Result<usize, String> {
            self.events.lock().unwrap().push("checkpoint_all");
            if self
                .fail_checkpoint
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err("simulated checkpoint failure".into());
            }
            Ok(1)
        }
        fn record_collection(
            &self,
            _config: &rekha_core::config::CollectionConfig,
            _shard: Option<ShardId>,
        ) -> Result<(), String> {
            self.events.lock().unwrap().push("record_collection");
            Ok(())
        }

        fn materialize_collection(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
        ) -> Result<(), String> {
            self.events.lock().unwrap().push("materialize_collection");
            if self
                .fail_materialize
                .load(std::sync::atomic::Ordering::SeqCst)
            {
                return Err("simulated materialize failure".into());
            }
            Ok(())
        }
        fn drop_collection(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
        ) -> Result<(), String> {
            Ok(())
        }
        fn drop_collection_all(&self, _collection_id: &uuid::Uuid) -> Result<(), String> {
            Ok(())
        }
        fn reserve_tx_ids(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
            _tx_id: uuid::Uuid,
            _ids: &[rekha_core::types::Id],
        ) -> Result<(), String> {
            Ok(())
        }
        fn release_tx_ids(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
            _tx_id: &uuid::Uuid,
        ) -> Result<(), String> {
            Ok(())
        }
        fn apply_batch(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
            ops: &[rekha_core::op::Operation],
            _index: u64,
            _dimension: usize,
        ) -> Result<(), String> {
            self.events.lock().unwrap().push("apply_batch");
            let _ = ops;
            if self.slow_apply.load(std::sync::atomic::Ordering::SeqCst) {
                // Stand-in for the CPU-bound buffer flush into the HNSW graph.
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
            if self.fail_apply.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("simulated apply failure".into());
            }
            Ok(())
        }
    }

    /// A committed batch is CPU-bound: applying it drains the brute-force
    /// buffer into the HNSW graph. It must run on the blocking pool, not on the
    /// async workers that carry Raft heartbeats.
    ///
    /// This is the same failure the HTTP write path fixed with `offload`: a
    /// 250 ms apply on a one-worker runtime delays a 50 ms timer to 250 ms,
    /// which is past the election floor, so sustained writes cause elections.
    #[tokio::test(flavor = "multi_thread", worker_threads = 1)]
    async fn a_slow_apply_does_not_starve_the_runtime() {
        let provider = Arc::new(RecordingProvider::default());
        provider.slow_apply();
        let mut sm = ClusterStateMachine::new();
        sm.set_engine(provider);

        let entries = vec![Entry {
            log_id: make_log_id(1),
            payload: EntryPayload::Normal(ClusterOperation::Batch {
                collection_id: Uuid::new_v4(),
                ops: Vec::new(),
                dimension: 4,
            }),
        }];

        let started = std::time::Instant::now();
        let apply = tokio::spawn(async move { sm.apply(entries).await });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_millis(200),
            "a slow apply delayed the runtime for {elapsed:?}; it must run on the blocking pool"
        );
        apply
            .await
            .expect("apply task must not panic")
            .expect("apply must succeed");
    }

    /// The log is purged up to `last_log_id`, so the generations must cover that
    /// boundary *before* the archive is built. Checkpointing after archiving, or
    /// not at all, leaves a receiver needing purged entries.
    #[tokio::test]
    async fn snapshot_checkpoints_before_archiving_and_freezes_the_boundary() {
        let provider = Arc::new(RecordingProvider::default());
        let dir = tempfile::tempdir().expect("tempdir");
        let mut sm = ClusterStateMachine::new();
        sm.set_engine(provider.clone());
        sm.set_snapshot_store(Arc::new(
            SnapshotStore::open(dir.path(), "metadata").expect("store"),
        ));
        sm.last_applied = Some(make_log_id(7));

        let mut builder = sm.get_snapshot_builder().await;
        let snapshot = builder.build_snapshot().await.unwrap();

        assert_eq!(
            provider.events(),
            vec!["checkpoint_all", "snapshot_bytes"],
            "the checkpoint must happen before the archive is read"
        );
        assert_eq!(
            snapshot.meta.last_log_id,
            Some(make_log_id(7)),
            "the boundary is the applied index at build time"
        );
    }

    /// A snapshot that cannot cover its boundary must fail rather than ship and
    /// let openraft purge the entries it is missing.
    #[tokio::test]
    async fn a_failed_checkpoint_prevents_the_snapshot() {
        let provider = Arc::new(RecordingProvider::default());
        provider.fail_checkpoint();

        let mut sm = ClusterStateMachine::new();
        sm.set_engine(provider.clone());
        sm.last_applied = Some(make_log_id(4));

        let mut builder = sm.get_snapshot_builder().await;
        assert!(builder.build_snapshot().await.is_err());
        assert_eq!(
            provider.events(),
            vec!["checkpoint_all"],
            "nothing may be archived when the checkpoint failed"
        );
    }

    /// A decided owner set replicates, and rides in a snapshot.
    ///
    /// Ownership used to be derived from the voter set on every node. That is
    /// only sound while ownership never changes: after a shard moves, deriving
    /// it again silently reverts the move. So the decision is a log entry, and
    /// this asserts it is recorded identically on a node that received the log
    /// by snapshot rather than by replay.
    #[tokio::test]
    async fn a_decided_owner_set_travels_in_a_snapshot() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut source = ClusterStateMachine::for_metadata(1);
        source.set_engine(Arc::new(RecordingProvider::default()));
        source.set_snapshot_store(Arc::new(
            SnapshotStore::open(dir.path(), "metadata").expect("store"),
        ));
        source.last_applied = Some(make_log_id(3));

        source.apply_operation(&ClusterOperation::SetShardOwners {
            shard: ShardId(7),
            owners: vec![3, 1, 2],
        });
        assert_eq!(source.shard_owners.get(&7), Some(&vec![3, 1, 2]));

        let mut builder = source.get_snapshot_builder().await;
        builder.build_snapshot().await.expect("build");
        let served = source
            .get_current_snapshot()
            .await
            .expect("read")
            .expect("a snapshot");

        let target_dir = tempfile::tempdir().expect("tempdir");
        let mut target = ClusterStateMachine::for_metadata(2);
        target.set_engine(Arc::new(RecordingProvider::default()));
        target.set_snapshot_store(Arc::new(
            SnapshotStore::open(target_dir.path(), "metadata").expect("store"),
        ));
        target
            .install_snapshot(&served.meta, served.snapshot)
            .await
            .expect("install");

        assert_eq!(
            target.shard_owners.get(&7),
            Some(&vec![3, 1, 2]),
            "the owner table must arrive with the snapshot, not be derived"
        );
    }

    /// A duplicated or empty owner list is refused, not recorded. It is a
    /// proposer bug, and storing it would make routing depend on a
    /// configuration no replica could satisfy.
    #[test]
    fn a_malformed_owner_set_is_not_recorded() {
        let mut sm = ClusterStateMachine::for_metadata(1);
        sm.apply_operation(&ClusterOperation::SetShardOwners {
            shard: ShardId(1),
            owners: vec![1, 1, 2],
        });
        sm.apply_operation(&ClusterOperation::SetShardOwners {
            shard: ShardId(2),
            owners: vec![],
        });
        assert!(sm.shard_owners.is_empty(), "{:?}", sm.shard_owners);
    }

    /// A snapshot has to outlive the call that built it. openraft drops the
    /// reader it is handed, and a follower that needs a snapshot is the one that
    /// cannot catch up any other way — so "build, return, forget" is how a
    /// replica became permanently unrecoverable.
    #[tokio::test]
    async fn a_built_snapshot_is_persisted_and_served_by_a_later_call() {
        let dir = tempfile::tempdir().expect("tempdir");
        let mut sm = ClusterStateMachine::for_metadata(1);
        sm.set_engine(Arc::new(RecordingProvider::default()));
        sm.set_snapshot_store(Arc::new(
            SnapshotStore::open(dir.path(), "metadata").expect("store"),
        ));
        sm.last_applied = Some(make_log_id(11));

        let mut builder = sm.get_snapshot_builder().await;
        let built = builder.build_snapshot().await.expect("build");
        assert_eq!(built.meta.last_log_id, Some(make_log_id(11)));

        // A different call, after the builder's return value is gone.
        let served = sm
            .get_current_snapshot()
            .await
            .expect("read")
            .expect("the snapshot must still exist");
        assert_eq!(served.meta.snapshot_id, built.meta.snapshot_id);
        assert_eq!(served.meta.last_log_id, Some(make_log_id(11)));
    }

    /// A metadata archive and a shard archive are both `SnapshotPayload`s to
    /// bincode. Without an identity check the wrong one installs cleanly and
    /// replaces the group's state with the other group's.
    #[tokio::test]
    async fn a_metadata_snapshot_is_refused_by_a_shard_group() {
        let meta_dir = tempfile::tempdir().expect("tempdir");
        let mut meta_sm = ClusterStateMachine::for_metadata(1);
        meta_sm.set_engine(Arc::new(RecordingProvider::default()));
        meta_sm.set_snapshot_store(Arc::new(
            SnapshotStore::open(meta_dir.path(), "metadata").expect("store"),
        ));
        meta_sm.last_applied = Some(make_log_id(5));

        let mut builder = meta_sm.get_snapshot_builder().await;
        builder.build_snapshot().await.expect("build");
        let served = meta_sm
            .get_current_snapshot()
            .await
            .expect("read")
            .expect("a snapshot");

        let shard_dir = tempfile::tempdir().expect("tempdir");
        let mut shard_sm = ClusterStateMachine::for_shard(2, ShardId(5));
        shard_sm.set_engine(Arc::new(RecordingProvider::default()));
        shard_sm.set_snapshot_store(Arc::new(
            SnapshotStore::open(shard_dir.path(), "shard:5").expect("store"),
        ));

        let err = shard_sm
            .install_snapshot(&served.meta, served.snapshot)
            .await
            .expect_err("a metadata snapshot must not install into a shard group");
        let message = err.to_string();
        assert!(message.contains("refusing to install"), "{message}");
        assert!(message.contains("shard:5"), "{message}");
    }

    /// Installing restores the engine first and then adopts the metadata, and it
    /// must keep its own engine handle: the deserialised copy has none.
    /// A data batch is applied with the entry's log index as the sequence, so
    /// replay is idempotent and a snapshot boundary means the same number
    /// everywhere.
    #[tokio::test]
    async fn a_batch_is_applied_with_its_log_index() {
        let provider = Arc::new(RecordingProvider::default());
        let mut sm = ClusterStateMachine::new();
        sm.set_engine(provider.clone());
        let cid = Uuid::new_v4();

        let entry = Entry {
            log_id: make_log_id(9),
            payload: EntryPayload::Normal(ClusterOperation::Batch {
                collection_id: cid,
                ops: Vec::new(),
                dimension: 4,
            }),
        };
        let responses = sm.apply(vec![entry]).await.unwrap();

        assert_eq!(provider.events(), vec!["apply_batch"]);
        assert_eq!(responses.len(), 1);
        assert!(
            responses[0].contains("\"seq\":9"),
            "response must report the index: {}",
            responses[0]
        );
        assert!(!sm.apply_failed());
    }

    /// A committed entry that cannot be applied must stop the node answering
    /// rather than let it serve a state that disagrees with its own log.
    #[tokio::test]
    async fn a_failed_apply_marks_the_node_not_ready() {
        let provider = Arc::new(RecordingProvider::default());
        provider.fail_apply();
        let failures = Arc::new(ApplyFailureState::new());

        let mut sm = ClusterStateMachine::new();
        sm.set_engine(provider.clone());
        sm.set_apply_failure_state(failures.clone());

        let entry = Entry {
            log_id: make_log_id(2),
            payload: EntryPayload::Normal(ClusterOperation::Batch {
                collection_id: Uuid::new_v4(),
                ops: Vec::new(),
                dimension: 4,
            }),
        };
        // apply() must fail the group: continuing would apply later entries
        // while the failed one is missing, and openraft would record it as
        // applied.
        assert!(sm.apply(vec![entry]).await.is_err());

        assert!(sm.apply_failed());
        assert_eq!(
            sm.last_applied, None,
            "a failed entry must not be reported as applied"
        );
        assert!(
            failures.is_failed(),
            "the shared apply-failure state must be raised"
        );
    }

    #[tokio::test]
    async fn install_restores_the_engine_then_adopts_metadata() {
        let source_provider = Arc::new(RecordingProvider::default());
        let mut source = ClusterStateMachine::new();
        source.set_engine(source_provider.clone());
        let source_dir = tempfile::tempdir().expect("tempdir");
        source.set_snapshot_store(Arc::new(
            SnapshotStore::open(source_dir.path(), "metadata").expect("store"),
        ));
        source.last_applied = Some(make_log_id(5));
        source.nodes.insert(
            1,
            NodeInfo {
                node_id: 1,
                addr: "127.0.0.1:8001".into(),
            },
        );
        source.placements.insert(Uuid::new_v4(), ShardId(3));

        let snapshot = source
            .get_snapshot_builder()
            .await
            .build_snapshot()
            .await
            .unwrap();

        let target_provider = Arc::new(RecordingProvider::default());
        let mut target = ClusterStateMachine::new();
        target.set_engine(target_provider.clone());

        target
            .install_snapshot(&snapshot.meta, snapshot.snapshot)
            .await
            .unwrap();

        assert_eq!(target_provider.events(), vec!["restore_bytes"]);
        assert_eq!(target.last_applied, Some(make_log_id(5)));
        assert_eq!(target.nodes.len(), 1);
        assert_eq!(target.placements.len(), 1);
        assert!(
            target.engine.is_some(),
            "install must keep this node's engine handle, not adopt a skipped one"
        );
    }

    /// A node that joins from a snapshot must be able to answer requests.
    ///
    /// Routing reads a collection's catalog row and authorization reads the
    /// caller's role, so a snapshot that carried only the placement map would
    /// leave the receiver unable to serve anything. Before the registry was
    /// part of the metadata snapshot, this target catalog stayed empty.
    #[tokio::test]
    async fn a_metadata_snapshot_rebuilds_the_registry_on_the_receiver() {
        use rekha_core::config::CollectionConfig;
        use rekha_core::types::Distance;
        use rekha_storage::{Catalog, RedbCatalog};

        let source_dir = tempfile::tempdir().expect("tempdir");
        let source_catalog =
            Arc::new(RedbCatalog::open(source_dir.path().join("catalog.redb")).expect("catalog"));
        source_catalog.create_tenant("acme").expect("tenant");
        source_catalog
            .create_database("acme", "prod")
            .expect("database");
        let mut config = CollectionConfig::new("docs".into(), 3, Distance::L2);
        config.tenant = "acme".into();
        config.database = "prod".into();
        source_catalog
            .record_collection(&config, Some(ShardId(2)))
            .expect("collection");
        let user = rekha_core::auth::UserRecord {
            id: "u1".into(),
            name: "operator".into(),
            enabled: true,
            created_at_ms: 1,
        };
        source_catalog.create_user(&user).expect("user");

        let mut source = ClusterStateMachine::for_metadata(1);
        source.set_catalog(source_catalog.clone());
        source.set_engine(Arc::new(RecordingProvider::default()));
        let source_dir = tempfile::tempdir().expect("tempdir");
        source.set_snapshot_store(Arc::new(
            SnapshotStore::open(source_dir.path(), "metadata").expect("store"),
        ));
        source.last_applied = Some(make_log_id(9));
        source.placements.insert(config.id, ShardId(2));

        let snapshot = source
            .get_snapshot_builder()
            .await
            .build_snapshot()
            .await
            .unwrap();

        // The receiver starts with nothing: no rows, no users.
        let target_dir = tempfile::tempdir().expect("tempdir");
        let target_catalog =
            Arc::new(RedbCatalog::open(target_dir.path().join("catalog.redb")).expect("catalog"));
        assert!(
            target_catalog
                .list_collections_all()
                .expect("empty")
                .is_empty(),
            "the receiver must start empty for this test to mean anything"
        );

        let mut target = ClusterStateMachine::for_metadata(2);
        target.set_catalog(target_catalog.clone());
        target.set_engine(Arc::new(RecordingProvider::default()));
        target
            .install_snapshot(&snapshot.meta, snapshot.snapshot)
            .await
            .unwrap();

        let rows = target_catalog.list_collections_all().expect("rows");
        assert_eq!(rows.len(), 1, "the collection row must be restored");
        assert_eq!(rows[0].shard, Some(ShardId(2)));
        assert_eq!(
            rows[0].config.name, "docs",
            "the row must carry the config, not just the id"
        );
        assert_eq!(
            target_catalog.list_tenants().expect("tenants"),
            vec!["acme".to_owned()]
        );
        assert_eq!(
            target_catalog.get_user("u1").expect("user").map(|u| u.name),
            Some("operator".to_owned()),
            "authorization needs the user, not only the collection"
        );
        // The placement map travels too — it is what a shard group uses to
        // scope its snapshots — but the *routing* answer is the row above.
        assert_eq!(target.placements.get(&rows[0].config.id), Some(&ShardId(2)));
    }

    #[tokio::test]
    async fn test_applied_state() {
        let mut sm = ClusterStateMachine::new();
        let (last_applied, _membership) = sm.applied_state().await.unwrap();
        assert_eq!(last_applied, None);
    }
}

#[cfg(test)]
mod catalog_apply_tests {
    use super::*;
    use crate::placement::{Placement, ShardId};
    use openraft::CommittedLeaderId;
    use rekha_core::auth::{Permission, RoleRecord, UserRecord};
    use rekha_core::op::Operation;
    use rekha_core::types::Embedding;
    use rekha_storage::RedbCatalog;
    use std::collections::HashSet;
    use std::sync::Mutex;

    fn log_id(index: u64) -> LogId<u64> {
        LogId::new(CommittedLeaderId::new(1, 0), index)
    }

    fn entry(index: u64, op: ClusterOperation) -> openraft::Entry<RaftTypeConfig> {
        openraft::Entry {
            log_id: log_id(index),
            payload: openraft::EntryPayload::Normal(op),
        }
    }

    /// The engine seam, without the engine crate.
    ///
    /// `rekha-cluster` depends on the `EngineSnapshotProvider` trait, not on
    /// the engine, so the tests provide the smallest honest implementation:
    /// applied batches are counted per (collection, shard), and the lifecycle
    /// calls are recorded. That is exactly what the state machine promises the
    /// engine, and it keeps these tests free of WAL and HNSW timing.
    #[derive(Default)]
    struct RecordingProvider {
        applied: Mutex<std::collections::HashMap<(Uuid, Option<ShardId>), usize>>,
        materialized: Mutex<HashSet<(Uuid, Option<ShardId>)>>,
        fail_apply: std::sync::atomic::AtomicBool,
    }

    impl RecordingProvider {
        fn count(&self, collection: Uuid, shard: Option<ShardId>) -> usize {
            self.applied
                .lock()
                .unwrap()
                .get(&(collection, shard))
                .copied()
                .unwrap_or(0)
        }
        fn is_materialized(&self, collection: Uuid, shard: Option<ShardId>) -> bool {
            self.materialized
                .lock()
                .unwrap()
                .contains(&(collection, shard))
        }
        fn fail_apply(&self) {
            self.fail_apply
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }

    impl EngineSnapshotProvider for RecordingProvider {
        fn snapshot_bytes(
            &self,
            _state: &[u8],
            _shard: Option<ShardId>,
            _collections: &[uuid::Uuid],
        ) -> Result<Vec<u8>, String> {
            Ok(Vec::new())
        }
        fn restore_bytes(
            &self,
            _shard: Option<ShardId>,
            _archive: &[u8],
        ) -> Result<Vec<u8>, String> {
            Ok(Vec::new())
        }
        fn snapshot_state(&self, _archive: &[u8]) -> Result<Vec<u8>, String> {
            Ok(Vec::new())
        }
        fn checkpoint_all(
            &self,
            _shard: Option<ShardId>,
            _collections: &[uuid::Uuid],
        ) -> Result<usize, String> {
            Ok(0)
        }
        fn record_collection(
            &self,
            _config: &rekha_core::config::CollectionConfig,
            _shard: Option<ShardId>,
        ) -> Result<(), String> {
            Ok(())
        }
        fn materialize_collection(
            &self,
            collection_id: &uuid::Uuid,
            shard: Option<ShardId>,
        ) -> Result<(), String> {
            self.materialized
                .lock()
                .unwrap()
                .insert((*collection_id, shard));
            Ok(())
        }
        fn drop_collection(
            &self,
            collection_id: &uuid::Uuid,
            shard: Option<ShardId>,
        ) -> Result<(), String> {
            self.materialized
                .lock()
                .unwrap()
                .remove(&(*collection_id, shard));
            self.applied
                .lock()
                .unwrap()
                .remove(&(*collection_id, shard));
            Ok(())
        }
        fn drop_collection_all(&self, collection_id: &uuid::Uuid) -> Result<(), String> {
            self.materialized
                .lock()
                .unwrap()
                .retain(|(id, _)| id != collection_id);
            self.applied
                .lock()
                .unwrap()
                .retain(|(id, _), _| id != collection_id);
            Ok(())
        }
        fn apply_batch(
            &self,
            collection_id: &uuid::Uuid,
            shard: Option<ShardId>,
            ops: &[Operation],
            _index: u64,
            _dimension: usize,
        ) -> Result<(), String> {
            if self.fail_apply.load(std::sync::atomic::Ordering::SeqCst) {
                return Err("injected apply failure".into());
            }
            *self
                .applied
                .lock()
                .unwrap()
                .entry((*collection_id, shard))
                .or_default() += ops.len();
            Ok(())
        }
        fn reserve_tx_ids(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
            _tx_id: uuid::Uuid,
            _ids: &[rekha_core::types::Id],
        ) -> Result<(), String> {
            Ok(())
        }
        fn release_tx_ids(
            &self,
            _collection_id: &uuid::Uuid,
            _shard: Option<ShardId>,
            _tx_id: &uuid::Uuid,
        ) -> Result<(), String> {
            Ok(())
        }
    }

    struct Harness {
        sm: ClusterStateMachine,
        provider: Arc<RecordingProvider>,
        _dir: tempfile::TempDir,
    }

    fn harness(role: GroupRole) -> Harness {
        let dir = tempfile::tempdir().unwrap();
        let catalog = Arc::new(RedbCatalog::open(dir.path().join("catalog.redb")).unwrap());
        catalog.ensure_builtin_roles().unwrap();
        let provider = Arc::new(RecordingProvider::default());
        let mut sm = match role {
            GroupRole::Metadata => ClusterStateMachine::for_metadata(1),
            GroupRole::Shard(s) => ClusterStateMachine::for_shard(1, s),
        };
        sm.set_catalog(catalog);
        sm.set_engine(provider.clone() as Arc<dyn EngineSnapshotProvider>);
        Harness {
            sm,
            provider,
            _dir: dir,
        }
    }

    fn collection(id: Uuid, name: &str) -> rekha_core::config::CollectionConfig {
        let mut config = rekha_core::config::CollectionConfig::new(
            name.into(),
            4,
            rekha_core::types::Distance::L2,
        );
        config.id = id;
        config
    }

    fn add(id: &str, value: f32) -> Operation {
        Operation::Add {
            id: id.into(),
            embedding: Embedding::from(vec![value, 0.0, 0.0, 0.0]),
            metadata: None,
            document: None,
        }
    }

    #[tokio::test]
    async fn every_rbac_operation_applies_through_the_auth_store() {
        use rekha_auth::{AuthCommand, KeyMeta};

        let h = harness(GroupRole::Metadata);
        let mut sm = h.sm;
        let auth = Arc::new(rekha_auth::AuthService::in_memory(Vec::new()));
        sm.set_auth(auth.clone());
        let user = UserRecord {
            id: "u1".into(),
            name: "alice".into(),
            enabled: true,
            created_at_ms: 0,
        };
        let role = RoleRecord {
            id: "r1".into(),
            name: "analyst".into(),
            description: String::new(),
            built_in: false,
        };
        let perm = Permission {
            id: "p1".into(),
            action: "record.get".into(),
            tenant: None,
            database: None,
        };
        let key = KeyMeta {
            id: "k1".into(),
            name: "default".into(),
            key_hash: [1u8; 32],
            created_at_ms: 0,
            expires_at_ms: None,
            revoked_at_ms: None,
            last_used_ms: None,
        };
        let second = KeyMeta {
            id: "k2".into(),
            name: "second".into(),
            key_hash: [2u8; 32],
            created_at_ms: 0,
            expires_at_ms: None,
            revoked_at_ms: None,
            last_used_ms: None,
        };

        for (i, op) in [
            ClusterOperation::Auth(AuthCommand::CreateUserWithKey {
                user: user.clone(),
                key,
            }),
            ClusterOperation::Auth(AuthCommand::SetUserEnabled {
                user_id: user.id.clone(),
                enabled: false,
            }),
            ClusterOperation::Auth(AuthCommand::CreateKey {
                user_id: user.id.clone(),
                key: second.clone(),
            }),
            ClusterOperation::Auth(AuthCommand::DeleteKeyByHash {
                user_id: user.id.clone(),
                key_hash: second.key_hash,
            }),
            ClusterOperation::Auth(AuthCommand::CreateRole { role: role.clone() }),
            ClusterOperation::Auth(AuthCommand::AddPermission {
                role_id: role.id.clone(),
                permission: perm.clone(),
            }),
            ClusterOperation::Auth(AuthCommand::AssignRole {
                assignment: rekha_core::auth::RoleAssignment {
                    user_id: user.id.clone(),
                    role_id: role.id.clone(),
                    assigned_at_ms: 0,
                    assigned_by: "admin".into(),
                },
            }),
            ClusterOperation::Auth(AuthCommand::UnassignRole {
                user_id: user.id.clone(),
                role_id: role.id.clone(),
            }),
            ClusterOperation::Auth(AuthCommand::RemovePermission {
                role_id: role.id.clone(),
                permission_id: perm.id.clone(),
            }),
            ClusterOperation::Auth(AuthCommand::DeleteRole {
                role_id: role.id.clone(),
            }),
            ClusterOperation::Auth(AuthCommand::DeleteUser {
                user_id: user.id.clone(),
            }),
        ]
        .into_iter()
        .enumerate()
        {
            sm.apply(vec![entry(i as u64 + 1, op)])
                .await
                .expect("apply must not fail");
            assert!(
                !sm.apply_failed(),
                "a legal RBAC entry must not mark the node not-ready"
            );
        }

        assert!(auth.store().get_user(&user.id).unwrap().is_none());
        assert!(auth.store().get_role(&role.id).unwrap().is_none());
        assert_eq!(sm.last_applied, Some(log_id(11)));
    }

    #[tokio::test]
    async fn the_bootstrap_superadmin_is_one_entry_with_a_role() {
        use rekha_auth::{AuthCommand, KeyMeta};

        let h = harness(GroupRole::Metadata);
        let mut sm = h.sm;
        let auth = Arc::new(rekha_auth::AuthService::in_memory(Vec::new()));
        sm.set_auth(auth.clone());
        auth.ensure_builtin_roles().unwrap();
        let ready = Arc::new(std::sync::atomic::AtomicBool::new(false));
        sm.set_bootstrap_ready_flag(ready.clone());
        let role = auth.get_role_by_name("superadmin").unwrap().unwrap();
        let user = UserRecord {
            id: "admin".into(),
            name: "admin".into(),
            enabled: true,
            created_at_ms: 0,
        };
        let key = KeyMeta {
            id: "k1".into(),
            name: "bootstrap".into(),
            key_hash: [9u8; 32],
            created_at_ms: 0,
            expires_at_ms: None,
            revoked_at_ms: None,
            last_used_ms: None,
        };
        let command = AuthCommand::BootstrapAdmin {
            user: user.clone(),
            key,
            role_id: role.id.clone(),
        };

        sm.apply(vec![entry(1, ClusterOperation::Auth(command.clone()))])
            .await
            .unwrap();

        assert!(auth.store().get_user(&user.id).unwrap().is_some());
        assert!(
            !auth.store().get_user_roles(&user.id).unwrap().is_empty(),
            "the role must be granted in the same entry"
        );
        assert!(ready.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!sm.apply_failed());

        // Replaying the entry is the expected case after a restart.
        sm.apply(vec![entry(2, ClusterOperation::Auth(command))])
            .await
            .unwrap();
        assert!(!sm.apply_failed(), "a replay is not divergence");
    }

    #[tokio::test]
    async fn a_batch_prepare_and_commit_stage_then_apply() {
        let h = harness(GroupRole::Shard(ShardId(0)));
        let mut sm = h.sm;
        let provider = h.provider;
        let cid = Uuid::new_v4();
        sm.apply(vec![entry(
            1,
            ClusterOperation::AddCollection {
                config: collection(cid, "docs"),
                shard: Some(ShardId(0)),
            },
        )])
        .await
        .unwrap();
        assert!(provider.is_materialized(cid, Some(ShardId(0))));

        sm.apply(vec![entry(
            2,
            ClusterOperation::Batch {
                collection_id: cid,
                ops: vec![add("a", 1.0)],
                dimension: 4,
            },
        )])
        .await
        .unwrap();
        assert_eq!(provider.count(cid, Some(ShardId(0))), 1);

        let tx = Uuid::new_v4();
        sm.apply(vec![entry(
            3,
            ClusterOperation::PrepareBatch {
                tx_id: tx,
                collection_id: cid,
                ops: vec![add("b", 2.0)],
                dimension: 4,
            },
        )])
        .await
        .unwrap();
        assert!(sm.prepared_txs.contains_key(&tx));
        assert_eq!(
            provider.count(cid, Some(ShardId(0))),
            1,
            "a prepared transaction must not be visible"
        );

        sm.apply(vec![entry(4, ClusterOperation::CommitBatch { tx_id: tx })])
            .await
            .unwrap();
        assert!(sm.prepared_txs.is_empty());
        assert_eq!(provider.count(cid, Some(ShardId(0))), 2);

        // A replay of the commit is idempotent.
        sm.apply(vec![entry(5, ClusterOperation::CommitBatch { tx_id: tx })])
            .await
            .unwrap();
        assert_eq!(provider.count(cid, Some(ShardId(0))), 2);
        assert!(!sm.apply_failed());
    }

    #[tokio::test]
    async fn an_aborted_transaction_never_becomes_visible() {
        let h = harness(GroupRole::Shard(ShardId(0)));
        let mut sm = h.sm;
        let provider = h.provider;
        let cid = Uuid::new_v4();
        sm.apply(vec![entry(
            1,
            ClusterOperation::AddCollection {
                config: collection(cid, "abort"),
                shard: Some(ShardId(0)),
            },
        )])
        .await
        .unwrap();

        let tx = Uuid::new_v4();
        sm.apply(vec![entry(
            2,
            ClusterOperation::PrepareBatch {
                tx_id: tx,
                collection_id: cid,
                ops: vec![add("a", 1.0)],
                dimension: 4,
            },
        )])
        .await
        .unwrap();
        sm.apply(vec![entry(3, ClusterOperation::AbortBatch { tx_id: tx })])
            .await
            .unwrap();
        assert!(sm.prepared_txs.is_empty());
        assert_eq!(provider.count(cid, Some(ShardId(0))), 0);
        assert!(!sm.apply_failed());
    }

    #[tokio::test]
    async fn a_failed_commit_marks_the_node_not_ready() {
        let h = harness(GroupRole::Shard(ShardId(0)));
        let mut sm = h.sm;
        let provider = h.provider;
        let failures = Arc::new(ApplyFailureState::new());
        sm.set_apply_failure_state(failures.clone());
        let cid = Uuid::new_v4();
        sm.apply(vec![entry(
            1,
            ClusterOperation::AddCollection {
                config: collection(cid, "fail"),
                shard: Some(ShardId(0)),
            },
        )])
        .await
        .unwrap();
        let tx = Uuid::new_v4();
        sm.apply(vec![entry(
            2,
            ClusterOperation::PrepareBatch {
                tx_id: tx,
                collection_id: cid,
                ops: vec![add("a", 1.0)],
                dimension: 4,
            },
        )])
        .await
        .unwrap();
        provider.fail_apply();
        assert!(
            sm.apply(vec![entry(3, ClusterOperation::CommitBatch { tx_id: tx })])
                .await
                .is_err()
        );
        assert!(
            failures.is_failed(),
            "a committed entry that cannot apply must stop readiness"
        );
        assert_eq!(
            sm.last_applied,
            Some(log_id(2)),
            "the failed commit must not advance the applied index"
        );
    }

    #[tokio::test]
    async fn a_tombstoned_collection_is_not_resurrected_by_an_add_collection_replay() {
        let h = harness(GroupRole::Shard(ShardId(0)));
        let mut sm = h.sm;
        let catalog = sm.catalog.clone().unwrap();
        let cid = Uuid::new_v4();
        let config = collection(cid, "reused");
        catalog
            .create_collection(&config, Some(ShardId(0)))
            .unwrap();
        catalog.tombstone_collection(&cid, 10).unwrap();

        sm.apply(vec![entry(
            11,
            ClusterOperation::AddCollection {
                config,
                shard: Some(ShardId(0)),
            },
        )])
        .await
        .unwrap();

        assert!(!sm.apply_failed());
        assert!(
            catalog.get_collection_by_id(&cid).unwrap().is_none(),
            "a replayed AddCollection must not recreate a tombstoned id"
        );
    }

    #[tokio::test]
    async fn namespaces_and_transaction_decisions_are_recorded() {
        let h = harness(GroupRole::Metadata);
        let mut sm = h.sm;
        let catalog = sm.catalog.clone().unwrap();
        sm.apply(vec![entry(
            1,
            ClusterOperation::CreateTenant {
                name: "acme".into(),
            },
        )])
        .await
        .unwrap();
        sm.apply(vec![entry(
            2,
            ClusterOperation::CreateDatabase {
                tenant: "acme".into(),
                name: "vectors".into(),
            },
        )])
        .await
        .unwrap();
        assert!(
            catalog
                .list_tenants()
                .unwrap()
                .contains(&"acme".to_string())
        );
        assert!(
            catalog
                .list_databases()
                .unwrap()
                .contains(&("acme".to_string(), "vectors".to_string()))
        );

        let tx = Uuid::new_v4();
        sm.apply(vec![entry(
            3,
            ClusterOperation::CommitTx {
                tx_id: tx,
                shards: vec![ShardId(0)],
            },
        )])
        .await
        .unwrap();
        assert!(sm.committed_txs.contains(&tx));
        sm.apply(vec![entry(4, ClusterOperation::AbortTx { tx_id: tx })])
            .await
            .unwrap();
        assert!(!sm.committed_txs.contains(&tx));
    }

    #[tokio::test]
    async fn ownership_and_voter_updates_reach_the_live_registry() {
        let h = harness(GroupRole::Metadata);
        let mut sm = h.sm;
        let placement = Arc::new(Placement::new(2, 2, [1u64, 2]).unwrap());
        let shards = Arc::new(crate::shard::ShardCluster::new(placement));
        sm.set_shards(shards.clone(), h._dir.path().join("placement"));

        sm.apply(vec![entry(
            1,
            ClusterOperation::SetShardOwners {
                shard: ShardId(0),
                owners: vec![2, 1],
            },
        )])
        .await
        .unwrap();
        assert_eq!(shards.owners(ShardId(0)), vec![2, 1]);

        // A voter shrink needs a replication factor the smaller set can still
        // satisfy; the placement refuses an impossible one and the arm leaves
        // the registry untouched.
        let h2 = harness(GroupRole::Metadata);
        let mut sm2 = h2.sm;
        let placement = Arc::new(Placement::new(2, 1, [1u64, 2]).unwrap());
        let shards2 = Arc::new(crate::shard::ShardCluster::new(placement));
        sm2.set_shards(shards2.clone(), h2._dir.path().join("placement"));
        sm2.apply(vec![entry(
            1,
            ClusterOperation::SetVoters { voters: vec![2] },
        )])
        .await
        .unwrap();
        assert_eq!(shards2.placement().voters(), vec![2]);
        assert!(!sm2.apply_failed());
    }

    #[tokio::test]
    async fn removing_a_collection_drops_its_partition() {
        let h = harness(GroupRole::Shard(ShardId(0)));
        let mut sm = h.sm;
        let provider = h.provider;
        let cid = Uuid::new_v4();
        sm.apply(vec![entry(
            1,
            ClusterOperation::AddCollection {
                config: collection(cid, "gone"),
                shard: Some(ShardId(0)),
            },
        )])
        .await
        .unwrap();
        assert!(provider.is_materialized(cid, Some(ShardId(0))));

        sm.apply(vec![entry(
            2,
            ClusterOperation::RemoveCollection { collection_id: cid },
        )])
        .await
        .unwrap();
        assert!(
            !provider.is_materialized(cid, Some(ShardId(0))),
            "a removed collection is no longer materialized"
        );
        assert!(sm.placements.is_empty());
    }
}
