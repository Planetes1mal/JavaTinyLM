#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

manifest() {
    cat <<'MANIFEST'
Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca config.json 660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd
Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca generation_config.json 2325da0f15bb848e018c5ae071b7943332e9f871d6b60e2ed22ca97d4cb993d2
Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca tokenizer_config.json d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101
Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca tokenizer.json aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4
Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca model.safetensors f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b
Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca LICENSE 832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e
MANIFEST
}

mode=${1:-download}
case "$mode" in
    --manifest) manifest; exit 0 ;;
    download|--check) ;;
    *) echo "Usage: $0 [--check|--manifest]" >&2; exit 2 ;;
esac

temporary=""
trap 'if [[ -n "$temporary" ]]; then rm -f "$temporary"; fi' EXIT
while read -r repo revision file expected; do
    directory="models/${repo##*/}"
    destination="$directory/$file"
    if [[ -f "$directory/REVISION" ]] && [[ "$(cat "$directory/REVISION")" != "$revision" ]]; then
        echo "FAIL $directory/REVISION mismatch" >&2
        exit 1
    fi
    if [[ ! -f "$destination" ]]; then
        if [[ "$mode" == --check ]]; then
            echo "FAIL missing $destination" >&2
            exit 1
        fi
        mkdir -p "$directory"
        temporary=$(mktemp "$directory/.download.XXXXXX")
        curl -fL --retry 3 "https://huggingface.co/$repo/resolve/$revision/$file" -o "$temporary"
        actual=$(shasum -a 256 "$temporary" | awk '{print $1}')
        if [[ "$actual" != "$expected" ]]; then
            echo "FAIL $destination downloaded SHA-256=$actual expected=$expected" >&2
            exit 1
        fi
        chmod 0644 "$temporary"
        mv "$temporary" "$destination"
        temporary=""
    else
        actual=$(shasum -a 256 "$destination" | awk '{print $1}')
        if [[ "$actual" != "$expected" ]]; then
            echo "FAIL $destination SHA-256=$actual expected=$expected (file preserved)" >&2
            exit 1
        fi
    fi
    if [[ "$mode" == --check ]]; then
        [[ -f "$directory/REVISION" ]] || { echo "FAIL missing $directory/REVISION" >&2; exit 1; }
    else
        chmod 0644 "$destination"
        printf '%s\n' "$revision" > "$directory/REVISION"
    fi
    printf 'PASS %-48s sha256=%s\n' "${repo##*/}/$file" "$expected"
done < <(manifest)
