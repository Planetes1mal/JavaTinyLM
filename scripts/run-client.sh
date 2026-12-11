#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
./mvnw -q -pl client -am -DskipTests install
exec ./mvnw -q -pl client javafx:run
