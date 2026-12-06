#!/usr/bin/env bash
# Desxifra el codi (codi.tar.gz.enc) amb la clau privada del secret CODE_PRIVATE_KEY.
# Al repositori privat (on el codi és en clar) no fa res.
set -euo pipefail
[ -f codi.tar.gz.enc ] || exit 0
if [ -z "${CODE_PRIVATE_KEY:-}" ]; then echo "Falta el secret CODE_PRIVATE_KEY" >&2; exit 1; fi
umask 077
k=$(mktemp); s=$(mktemp)
printf '%s\n' "$CODE_PRIVATE_KEY" > "$k"
openssl pkeyutl -decrypt -inkey "$k" -in codi.key.enc -out "$s"
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in codi.tar.gz.enc -pass "file:$s" | tar xz
rm -f "$k" "$s"
echo "Codi desxifrat."
