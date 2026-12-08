//! A collection that was deleted must stay deleted across a restart, and
//! re-creating its name must not resurrect the old id's records or make replay
//! fail.
//!
//! This is the regression for the bug that made every node report `/ready` 503
//! after a drop/re-create cycle: a shard group replayed the old
//! `AddCollection` after the metadata group had removed the row, got
//! `already exists` from the name index, then `not found` from the engine, and
//! marked the node diverged forever.

mod common;

use std::time::{Duration, Instant};

use common::*;
use serde_json::json;
use uuid::Uuid;

const NODES: usize = 3;

async fn create_collection(nodes: &[Node], name: &str) -> Uuid {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let (status, body) = post_json(
            &nodes[0],
            "/api/v2/collections",
            json!({"name": name, "dimension": DIM, "distance": "l2"}),
        )
        .await;
        if status == 200 {
            return serde_json::from_str::<serde_json::Value>(&body).expect("json")["id"]
                .as_str()
                .expect("id")
                .parse()
                .expect("uuid");
        }
        // A delete that committed on the leader may still be applying on the
        // node this request reached; a name conflict is transient here.
        assert!(
            (status == 409 || status == 503) && Instant::now() < deadline,
            "create {name}: {status} {body}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

async fn add(nodes: &[Node], id: Uuid, ids: &[&str]) {
    let deadline = Instant::now() + Duration::from_secs(30);
    loop {
        let embeddings: Vec<Vec<f32>> = ids.iter().map(|_| vec![0.25f32; DIM]).collect();
        let (status, body) = post_json(
            &nodes[0],
            &format!("/api/v2/collections/{id}/add"),
            json!({"ids": ids, "embeddings": embeddings}),
        )
        .await;
        if status == 200 {
            return;
        }
        assert!(
            (status == 404 || status == 503) && Instant::now() < deadline,
            "add to {id}: {status} {body}"
        );
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_deleted_collection_stays_deleted_and_a_reused_name_does_not_brick_restart() {
    let _serial = SERIAL.lock().await;

    let dirs: Vec<_> = (0..NODES).map(|_| temp_dir()).collect();
    let ports: Vec<u16> = (0..NODES).map(|_| free_port()).collect();
    let nodes = spawn_cluster(&dirs, &ports);
    wait_ready(&nodes).await;
    wait_voters(&nodes, NODES).await;

    let old_id = create_collection(&nodes, "reused").await;
    add(&nodes, old_id, &["old-a", "old-b"]).await;

    let response = client()
        .delete(nodes[0].url(&format!("/api/v2/collections/{old_id}")))
        .header("x-chroma-token", KEY)
        .send()
        .await
        .expect("delete request");
    assert_eq!(response.status().as_u16(), 200, "delete: {:?}", response);

    // Re-create the same name with a new id. This is the step that used to
    // make replay fail with `already exists` and then `not found`.
    let new_id = create_collection(&nodes, "reused").await;
    assert_ne!(old_id, new_id, "re-create must allocate a new id");
    add(&nodes, new_id, &["new-a"]).await;

    // Restart every node. The shard logs still contain the old id's
    // AddCollection and Batch entries; the tombstone must make them no-ops.
    drop(nodes);
    tokio::time::sleep(Duration::from_secs(2)).await;

    let nodes = spawn_cluster(&dirs, &ports);
    wait_ready(&nodes).await;
    wait_voters(&nodes, NODES).await;

    for node in &nodes {
        let ready = client()
            .get(node.url("/ready"))
            .header("x-chroma-token", KEY)
            .send()
            .await
            .expect("ready request");
        assert_eq!(
            ready.status().as_u16(),
            200,
            "node {} must be ready after replay; body: {}",
            node.id,
            ready.text().await.unwrap_or_default()
        );
    }

    let listed = client()
        .get(nodes[0].url("/api/v2/collections"))
        .header("x-chroma-token", KEY)
        .send()
        .await
        .expect("list request")
        .json::<serde_json::Value>()
        .await
        .expect("list json");
    let collections = listed.as_array().expect("collection array");
    assert_eq!(
        collections.len(),
        1,
        "only the new collection remains: {listed}"
    );
    assert_eq!(collections[0]["id"], new_id.to_string(), "{listed}");
    assert_eq!(collections[0]["count"], 1, "{listed}");

    // The old id must be gone, not just hidden by the name index.
    let old = client()
        .get(nodes[0].url(&format!("/api/v2/collections/{old_id}")))
        .header("x-chroma-token", KEY)
        .send()
        .await
        .expect("old id request");
    assert_eq!(
        old.status().as_u16(),
        404,
        "a deleted collection id must stay deleted"
    );

    // The old id's records must not be readable through the new collection.
    let (status, body) = post_json_retrying(
        &nodes[0],
        &format!("/api/v2/collections/{new_id}/get"),
        json!({"ids": ["old-a", "old-b"]}),
    )
    .await;
    assert_eq!(status, 200, "get old ids: {body}");
    let got: serde_json::Value = serde_json::from_str(&body).expect("json");
    assert!(
        got["ids"].as_array().is_some_and(|ids| ids.is_empty()),
        "old records must not be visible through the new collection: {got}"
    );
}
