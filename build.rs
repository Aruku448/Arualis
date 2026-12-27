fn main() {
    println!("cargo:rerun-if-changed=assets/brand/arualis.ico");
    println!("cargo:rerun-if-changed=assets/brand/arualis.rc");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows") {
        embed_resource::compile_for(
            "assets/brand/arualis.rc",
            ["arualis"],
            embed_resource::ParamsIncludeDirs(["assets/brand"]),
        )
        .manifest_optional()
        .expect("failed to compile the Windows application icon");
    }
}
