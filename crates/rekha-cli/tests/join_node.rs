//! A node joins a running cluster without restarting anyone.
//!
//! This is the property the whole membership guard was blocking: a node could
//! not be added while shards were placed, and it could not be added *at all*
//! without editing `--peers` on every existing node and restarting them —
//! because nothing in the process could reach a node the flag did not mention.
//!
//! Two things make it work, and both are asserted here:
//!
//! 1. A joining node has no placement. It hosts nothing, so it changes no shard's
//!    owner set, which is why admitting it as a *learner* is safe.
//! 2. Its address becomes a committed log entry. The leader can then reach it,
//!    and so can it reach everyone else once it has replayed the log — with an
//!    empty `--peers` of its own.
//!
//! What is asserted is what an operator relies on: after one command the new
//! node serves requests that require the catalog *and* the rest of the cluster,
//! and the cluster it joined is unaffected.

mod common;

use std::path::PathBuf;
use std::time::{Duration, Instant};

use common::*;
use serde_json::json;

const EXISTING: usize = 4;
const JOINING_ID: u64 = 5;

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_new_node_joins_without_restarting_the_cluster() {
    let _serial = SERIAL.lock().await;

    let dirs: Vec<PathBuf> = (0..EXISTING).map(|_| temp_dir()).collect();
    let ports: Vec<u16> = (0..EXISTING).map(|_| free_port()).collect();
    let nodes = spawn_cluster(&dirs, &ports);
    wait_ready(&nodes).await;
    wait_voters(&nodes, EXISTING).await;

    // A collection with data, so joining means learning something rather than
    // replaying an empty log.
    let (status, body) = post_json_retrying(
        &nodes[0],
        "/api/v2/collections",
        json!({"name": "joined", "dimension": DIM, "distance": "l2"}),
    )
    .await;
    assert_eq!(status, 200, "create: {body}");
    let collection: uuid::Uuid =
        serde_json::from_str::<serde_json::Value>(&body).expect("json")["id"]
            .as_str()
            .expect("id")
            .parse()
            .expect("uuid");

    let embeddings: Vec<Vec<f32>> = vec![vec![0.1f32; DIM], vec![0.9f32; DIM]];
    let (status, body) = post_json_retrying(
        &nodes[0],
        &format!("/api/v2/collections/{collection}/add"),
        json!({"ids": vec!["a", "b"], "embeddings": embeddings}),
    )
    .await;
    assert_eq!(status, 200, "add: {body}");

    let leader_is = membership(&nodes[0].url(""))["leader"]
        .as_u64()
        .expect("a ready cluster has a leader");
    let leader = nodes
        .iter()
        .find(|node| node.id == leader_is)
        .expect("the leader is one of the nodes");
    let url = leader.url("");

    // One command: the joining node contacts a running member, is admitted as
    // a learner, learns the placement, and starts serving.
    let join_dir = temp_dir();
    let join_port = free_port();
    let joining = spawn_joining_node(&join_dir, join_port, JOINING_ID, &url);

    // Admission is asynchronous: the command returns once the learner is a
    // member, not once it has caught up. Readiness is the assertion that it did.
    wait_ready(std::slice::from_ref(&joining)).await;

    // The voter-set assertion already allows the auto-promoted set
    // (original voters or original plus the joined node); keep it.
    let placement: rekha_cluster::PlacementConfig = serde_json::from_slice(
        &std::fs::read(nodes[0].data_dir.join(rekha_cluster::PlacementConfig::FILE))
            .expect("placement file"),
    )
    .expect("placement document");
    assert!(
        placement.voters == (1..=EXISTING as u64).collect::<Vec<_>>()
            || placement.voters == (1..=JOINING_ID).collect::<Vec<_>>(),
        "voters must be original set or auto-promoted set: {:?}",
        placement.voters
    );

    // Poll `voters` (not the deprecated `members` alias) every 500ms for up
    // to 60s until the joined node moves from learner to voter; fail with the
    // last payload on expiry.
    let deadline = Instant::now() + Duration::from_secs(60);
    loop {
        let listed = membership(&nodes[0].url(""));
        let voters = listed["voters"]
            .as_array()
            .unwrap_or_else(|| panic!("membership must report voters: {listed}"));
        if voters.iter().any(|v| v.as_u64() == Some(JOINING_ID)) {
            break;
        }
        assert!(
            Instant::now() < deadline,
            "joined node was not promoted to voter within 60s: {listed}"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    }

    // The joining node serves a request that needs both halves of what it
    // learned: the collection's catalog row (or it would answer 404) and the
    // owner's address (or the count would be 0). Its own `--peers` is empty.
    // Polled, not read once: the node must never report fewer records than an
    // owner holds, but it may need a moment to reach one. A `0` that persists
    // is the failure this guards: a node that opened the shard's files before
    // replicating them answering for data it does not have.
    let deadline = Instant::now() + Duration::from_secs(90);
    let body = loop {
        let response = client()
            .get(joining.url(&format!("/api/v2/collections/{collection}")))
            .header("x-chroma-token", KEY)
            .send()
            .await
            .expect("request to the joining node");
        let status = response.status().as_u16();
        if status == 503 {
            // The shard group is still electing a leader or the request is
            // being forwarded; the API contract is to retry.
            assert!(
                Instant::now() < deadline,
                "the joining node kept returning 503 for 90s"
            );
            tokio::time::sleep(Duration::from_millis(500)).await;
            continue;
        }
        assert_eq!(
            status, 200,
            "the joining node must answer for a collection it does not host"
        );
        let body = response.json::<serde_json::Value>().await.expect("json");
        assert!(
            body["shard"].as_u64().is_some(),
            "the joining node must know where the collection lives; got {body}"
        );
        if body["count"].as_u64() == Some(2) {
            break body;
        }
        assert!(
            Instant::now() < deadline,
            "the joining node never reached 2 records within 90s; got {body}"
        );
        tokio::time::sleep(Duration::from_millis(500)).await;
    };
    assert_eq!(
        body["count"].as_u64(),
        Some(2),
        "the joining node must reach an owner to count the records; got {body}"
    );

    // And the cluster it joined is unaffected.
    let (status, body) = post_json_retrying(
        &nodes[0],
        &format!("/api/v2/collections/{collection}/count"),
        json!({}),
    )
    .await;
    assert_eq!(status, 200, "count after the join: {body}");
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&body).expect("json")["count"].as_u64(),
        Some(2),
        "the existing members must still serve their data: {body}"
    );
}

/// Two nodes that call `join` at the same moment must not be assigned the same
/// id.
///
/// Both read the leader's current maximum before either `AddNode` committed, so
/// both were given the next id. The later write overwrote the earlier node's
/// address, and the earlier process never caught up: the cluster reported two
/// voters while one of them was the wrong process.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_joins_are_assigned_distinct_ids() {
    let _serial = SERIAL.lock().await;

    let dirs = vec![temp_dir()];
    let ports = vec![free_port()];
    let nodes = spawn_cluster(&dirs, &ports);
    wait_ready(&nodes).await;
    wait_voters(&nodes, 1).await;
    let url = nodes[0].url("");

    // `0` asks the leader to assign an id. The joiners must stay alive for the
    // whole test: a `[a, b]` temporary would drop them (and kill their
    // processes) at the end of the readiness check.
    let joiners = vec![
        spawn_joining_node(&temp_dir(), free_port(), 0, &url),
        spawn_joining_node(&temp_dir(), free_port(), 0, &url),
    ];

    wait_ready(&joiners).await;

    // The property under test is id assignment, not promotion: two concurrent
    // joins must be recorded as three distinct members. Promotion is covered by
    // the single-join test above and by the 3-node integration runs.
    let deadline = Instant::now() + Duration::from_secs(60);
    let members = loop {
        let listed = membership(&nodes[0].url(""));
        let members: Vec<u64> = listed["members"]
            .as_array()
            .expect("members")
            .iter()
            .filter_map(|v| v.as_u64())
            .collect();
        if members.len() >= 3 {
            break members;
        }
        assert!(
            Instant::now() < deadline,
            "both joiners were not recorded as members: {listed}"
        );
        tokio::time::sleep(Duration::from_millis(250)).await;
    };
    let unique: std::collections::BTreeSet<u64> = members.iter().copied().collect();
    assert_eq!(
        unique.len(),
        members.len(),
        "two concurrent joins were assigned the same id: {members:?}"
    );
    assert_eq!(
        members.len(),
        3,
        "both joiners must be members: {members:?}"
    );
}
