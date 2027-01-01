#!/bin/bash
# usage: pack.sh LIBS OUT.apk   adds the arm64 libllama_*.so to dist/base.apk and signs it with a local test key
set -e
OUT=$(realpath -m "$2"); LIBS=$(realpath "$1"); cd "$(dirname "$0")/dist"; W=$(mktemp -d); K=${KEY:-$HOME/banc-test.p12}
python3 - base.apk $W/a.apk $LIBS <<'P'
import sys, shutil, zipfile, glob, os
shutil.copy(sys.argv[1], sys.argv[2])
with zipfile.ZipFile(sys.argv[2], 'a', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
    for f in sorted(glob.glob(sys.argv[3] + '/libllama_*.so')): z.write(f, 'lib/arm64-v8a/' + os.path.basename(f)); print(f)
P
[ -f $K ] || keytool -genkeypair -keystore $K -storetype PKCS12 -storepass testtest -alias test -keyalg RSA -keysize 2048 -validity 3650 -dname "CN=test"
java -cp apksig.jar:. Sign $W/a.apk "$OUT" $K testtest; rm -rf $W; ls -la "$OUT"
