import com.android.apksig.ApkSigner;
import java.io.*; import java.security.*; import java.security.cert.X509Certificate; import java.util.*;
public class Sign { public static void main(String[] a) throws Exception { // in, out, keystore, password
  KeyStore k = KeyStore.getInstance("PKCS12"); char[] p = a[3].toCharArray();
  try (InputStream i = new FileInputStream(a[2])) { k.load(i, p); }
  ApkSigner.SignerConfig c = new ApkSigner.SignerConfig.Builder("test", (PrivateKey) k.getKey("test", p), List.of((X509Certificate) k.getCertificate("test"))).build();
  new ApkSigner.Builder(List.of(c)).setInputApk(new File(a[0])).setOutputApk(new File(a[1])).setMinSdkVersion(33).build().sign(); } }
