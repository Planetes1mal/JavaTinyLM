#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
./mvnw -q -pl server -am -DskipTests package
exec java -jar server/target/javatinylm-server-1.0.0.jar "$@"
