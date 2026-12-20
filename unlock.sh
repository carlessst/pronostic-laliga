#!/usr/bin/env bash
# Desxifra el codi amb la clau privada del secret CODE_PRIVATE_KEY.
# El codi xifrat és a la branca «codi» del repositori públic (només l'última versió); si no, a l'arrel (còpies antigues).
# Al repositori privat (on el codi és en clar) no fa res.
set -euo pipefail
[ -d predictor ] && exit 0
if [ -z "${CODE_PRIVATE_KEY:-}" ]; then echo "Falta el secret CODE_PRIVATE_KEY" >&2; exit 1; fi
if [ ! -f codi.tar.gz.enc ]; then
  for i in 1 2 3 4 5 6; do
    if git fetch -q --depth 1 origin codi && git show FETCH_HEAD:codi.tar.gz.enc > codi.tar.gz.enc \
       && git show FETCH_HEAD:codi.key.enc > codi.key.enc; then break; fi
    [ $i = 6 ] && { echo "No he pogut baixar el codi xifrat" >&2; exit 1; }
    sleep $((i * 15))
  done
fi
umask 077
k=$(mktemp); s=$(mktemp)
printf '%s\n' "$CODE_PRIVATE_KEY" > "$k"
openssl pkeyutl -decrypt -inkey "$k" -in codi.key.enc -out "$s"
openssl enc -d -aes-256-cbc -pbkdf2 -iter 200000 -in codi.tar.gz.enc -pass "file:$s" | tar xz
rm -f "$k" "$s"
echo "Codi desxifrat."
