#!/usr/bin/env bash
# Builds the server jar and starts it on http://127.0.0.1:8080; extra arguments go to Spring Boot,
# for example --server.port=8081. JAVATINYLM_MODEL_PATH and JAVATINYLM_THREADS select the model and the
# worker threads (see server/src/main/resources/application.properties).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
./mvnw -q -pl server -am -DskipTests package
exec java -jar server/target/javatinylm-server-1.0.0.jar "$@"
