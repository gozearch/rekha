//! The first admin key comes from a file, not the environment.
//!
//! `init` writes a bootstrap admin key to `<data-dir>/bootstrap-admin.key`
//! (0600). Tests can supply a known key with `--admin-key-file`; the server
//! never reads `REKHA_API_KEY`.

mod common;

use common::*;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn the_server_bootstraps_from_a_key_file_not_the_environment() {
    let _serial = SERIAL.lock().await;
    let dir = temp_dir();
    let port = free_port();
    let node = spawn_node(&dir, port, 1, "", true);
    wait_ready(std::slice::from_ref(&node)).await;

    // The key supplied through `--admin-key-file` authenticates.
    let ok = client()
        .get(node.url("/api/v2/auth/whoami"))
        .header("x-chroma-token", KEY)
        .send()
        .await
        .expect("whoami");
    assert_eq!(ok.status().as_u16(), 200, "the admin key file must work");

    // A key that exists only in the environment is not a server credential.
    let rejected = client()
        .get(node.url("/api/v2/auth/whoami"))
        .header("x-chroma-token", "smoke-key-0123456789abcdef0123456789")
        .send()
        .await
        .expect("whoami");
    assert_eq!(
        rejected.status().as_u16(),
        401,
        "the server must not authenticate an environment key"
    );
}
