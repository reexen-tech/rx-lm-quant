# Build and release scripts

| Entry point | Responsibility |
| --- | --- |
| `dependencies.py` | validate the matrix and generate/download locked dependencies |
| `environment/build.sh` | build reusable build-env/runtime-env image pairs |
| `environment/verify.sh` | verify image identity, tools, dependencies, and optional GPU execution |
| `environment/export.sh` | export portable environment archives with SHA-256 manifests |
| `environment/load.sh` | verify, load, and recheck environment archives |
| `release/build.sh` | build, verify, and export three GPU images by default; CPU is explicit |
| `release/verify_bundle.sh` | verify product metadata, converter, native linkage, and GPU execution |
