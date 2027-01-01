#!/bin/bash
# usage: build.sh TOOLS LIBS OUT.apk   (no Android SDK needed)
# TOOLS holds aapt2, r8.jar, apksig.jar and android.jar (AOSP framework); LIBS holds libllama_*.so for arm64
set -e
cd "$(dirname "$0")"; T=$1; W=$(mktemp -d)
mkdir -p $W/gen $W/cls $W/apk/lib/arm64-v8a
$T/aapt2 compile --dir res -o $W/res.zip
$T/aapt2 link -o $W/base.apk -I $T/android.jar --manifest AndroidManifest.xml -A assets --java $W/gen $W/res.zip
javac -nowarn --release 17 -cp $T/android.jar -d $W/cls $(find java $W/gen -name '*.java')
java -cp $T/r8.jar com.android.tools.r8.D8 --release --min-api 33 --lib $T/android.jar --output $W/apk $(find $W/cls -name '*.class')
cp $2/libllama_*.so $W/apk/lib/arm64-v8a/ 2>/dev/null || echo "no native library"
# dist/ is enough to finish on a machine that has the NDK and a Java runtime: see pack.sh
cp $W/base.apk dist/base.apk; (cd dist && zip -q base.apk -j $W/apk/classes.dex)
cp $(readlink -f $T/apksig.jar) dist/apksig.jar; javac -nowarn --release 11 -cp dist/apksig.jar -d dist Sign.java
(cd $W/apk && zip -qr $W/base.apk classes.dex lib)
K=$T/test.p12; [ -f $K ] || keytool -genkeypair -keystore $K -storetype PKCS12 -storepass testtest -alias test -keyalg RSA -keysize 2048 -validity 3650 -dname "CN=test"
java -cp $T/apksig.jar Sign.java $W/base.apk "$3" $K testtest
rm -rf $W; ls -la "$3"
