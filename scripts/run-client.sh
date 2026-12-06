#!/usr/bin/env bash
# Starts one JavaFX chat window; run it again in another terminal for a second client.
# Override the server with JAVATINYLM_ENDPOINT=http://host:port; the window also lets you edit it.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
# Maven 3 resolves the engine for a single-module javafx:run only from the local repository.
./mvnw -q -pl client -am -DskipTests install
exec ./mvnw -q -pl client javafx:run
