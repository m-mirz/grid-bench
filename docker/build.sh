#!/usr/bin/env bash
# Builds the base image, the harness image and one image per tool.
# Usage: docker/build.sh [tool ...]   (default: harness + every tool-configs/ entry)
set -euo pipefail
cd "$(dirname "$0")/.."
export DOCKER_BUILDKIT=1

docker build -f docker/base.dockerfile -t grid-bench/base:latest .
targets=("$@")
if [ ${#targets[@]} -eq 0 ]; then
    targets=(harness $(ls tool-configs | grep -v '^harness$'))
fi
# Fuseki, the SPARQL store cgmes2pgm reads from (see docker/fuseki/PROVENANCE.md): no other
# tool starts it.
if printf '%s\n' "${targets[@]}" | grep -qx cgmes2pgm; then
    docker build -t grid-bench/fuseki:latest docker/fuseki
fi
for t in "${targets[@]}"; do
    echo "=== building grid-bench/$t"
    # A tool that needs more than Python packages (sienna: Julia) brings its own
    # Dockerfile; one on the JVM (a pom.xml) shares docker/java-tool.dockerfile.
    dockerfile=docker/tool.dockerfile
    [ -f "tool-configs/$t/pom.xml" ] && dockerfile=docker/java-tool.dockerfile
    [ -f "tool-configs/$t/Dockerfile" ] && dockerfile="tool-configs/$t/Dockerfile"
    extra=()
    # gridoxide is compiled from source (tool-configs/gridoxide/Dockerfile), as
    # its published wheel has neither KLU nor IPOPT. By default the source is
    # the pinned commit's tarball from GitHub, checked against its sha256: a
    # commit of gridoxide's main, as `Model`, which the adapters use, is newer
    # than its last release (v0.7.0). To benchmark other work instead, set
    # GRIDOXIDE_REPO to a gridoxide checkout and GRIDOXIDE_COMMIT to the
    # commit to build (default HEAD);
    # `git archive` exports exactly that commit, never uncommitted work. Either
    # way the tree becomes the `gridoxide` build context.
    if [ "$t" = gridoxide ] || [ "$t" = gridoxide_gpu ]; then
        src=$(mktemp -d)
        trap 'rm -rf "$src"' EXIT
        if [ -n "${GRIDOXIDE_REPO:-}" ]; then
            commit=$(git -C "$GRIDOXIDE_REPO" rev-parse "${GRIDOXIDE_COMMIT:-HEAD}")
            git -C "$GRIDOXIDE_REPO" archive "$commit" | tar -x -C "$src"
        else
            commit=946c37e87e41e1b2288f75ed3cdfcb4974462b84
            sha256=b540924c78f9927a225adb5236f8b490f6bc0fd68e1db018daebc63be761c682
            curl -sSfL -o "$src/gridoxide.tar.gz" \
                "https://github.com/m-mirz/gridoxide/archive/$commit.tar.gz"
            echo "$sha256  $src/gridoxide.tar.gz" | sha256sum -c --quiet
            tar -xzf "$src/gridoxide.tar.gz" -C "$src" --strip-components=1
            rm "$src/gridoxide.tar.gz"
        fi
        extra=(--build-context "gridoxide=$src" --build-arg "GRIDOXIDE_COMMIT=$commit")
    fi
    docker build -f "$dockerfile" --build-arg TOOL="$t" "${extra[@]}" -t "grid-bench/$t:latest" .
done
