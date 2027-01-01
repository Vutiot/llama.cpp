package local.banc;

import android.app.Activity;
import android.app.ActivityManager;
import android.app.AlertDialog;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Intent;
import android.content.IntentFilter;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.os.BatteryManager;
import android.os.Bundle;
import android.os.Handler;
import android.os.Looper;
import android.os.PowerManager;
import android.os.SystemClock;
import android.util.Log;
import android.view.Gravity;
import android.view.View;
import android.view.ViewGroup;
import android.view.WindowManager;
import android.widget.EditText;
import android.widget.HorizontalScrollView;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileOutputStream;
import java.io.IOException;
import java.io.InputStream;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/** Chat with Qwen3 0.6B on the phone GPU, with one of several llama.cpp versions, and live speed and heat. */
public class MainActivity extends Activity {
    static final String[] VERSIONS = { "Officielle", "Lecture rapide", "Tout", "Sans coopmat", "Lecture rapide + carnets" };
    static final int ON_SCREEN = 3; // the other versions are only started from adb
    static final String[] VERSION_IDS = { "master", "reads", "all", "off", "reads_budget" };
    static final String[] MODELS = { "Q4_K_M", "Q8_0", "Q4_0" };
    static final String[] SIZES = { "p100", "p500", "p1000", "p2000" };
    static final String[] SIZE_NAMES = { "Court message\n130 tokens", "Courrier\n480 tokens", "Long courrier\n970 tokens", "Compte rendu\n2080 tokens" };
    static final int N_CTX = 4096, N_THREADS = 4, MAX_ANSWER = 256, HEAT_RUNS = 5;
    static final long START_FREE = 4_600_000_000L, MIN_FREE = 3_500_000_000L;
    static final float MAX_TEMP = 42f;

    static class Result {
        int version, prompt, gen;
        boolean cold;
        double ttft, tps;
        float temp0, temp1;
        String text;
    }

    final ExecutorService worker = Executors.newSingleThreadExecutor();
    final Handler ui = new Handler(Looper.getMainLooper());

    int version = 0, model = 0;       // chosen on screen
    boolean busy = false, masterFirst = true;
    volatile boolean stop = false;

    // used by the worker thread only
    Engine engine;
    long handle = 0;
    int loadedVersion = -1, loadedModel = -1;
    boolean cold;
    int loads = 0;
    final boolean[] seen = new boolean[VERSIONS.length];

    TextView speed, first, temp, heat, state, send;
    TextView[] versionTabs, modelTabs;
    LinearLayout chat;
    ScrollView scroll;
    EditText input;
    List<View> actions = new ArrayList<>();
    float startTemp;
    long waitSince = 0;
    PowerManager power;

    // ---------- screen ----------

    int dp(float v) { return Math.round(v * getResources().getDisplayMetrics().density); }
    int color(int id) { return getColor(id); }

    GradientDrawable box(int colorId, float radius) {
        GradientDrawable g = new GradientDrawable();
        g.setColor(color(colorId));
        g.setCornerRadius(dp(radius));
        return g;
    }

    TextView label(String s, float size, int colorId) {
        TextView t = new TextView(this);
        t.setText(s);
        t.setTextSize(size);
        t.setTextColor(color(colorId));
        return t;
    }

    LinearLayout row() {
        LinearLayout l = new LinearLayout(this);
        l.setOrientation(LinearLayout.HORIZONTAL);
        return l;
    }

    TextView button(String s, Runnable r) {
        TextView b = label(s, 14, R.color.text);
        b.setGravity(Gravity.CENTER);
        b.setBackground(box(R.color.card, 12));
        b.setPadding(dp(14), dp(8), dp(14), dp(8));
        b.setMinHeight(dp(48));
        b.setClickable(true);
        b.setFocusable(true);
        b.setOnClickListener(v -> r.run());
        return b;
    }

    TextView[] tabs(LinearLayout root, String title, String[] names, java.util.function.IntConsumer pick) {
        LinearLayout r = row();
        r.setGravity(Gravity.CENTER_VERTICAL);
        r.addView(label(title, 13, R.color.soft), new LinearLayout.LayoutParams(dp(64), -2));
        TextView[] out = new TextView[names.length];
        for (int i = 0; i < names.length; i++) {
            final int k = i;
            out[i] = button(names[i], () -> pick.accept(k));
            out[i].setPadding(dp(4), dp(6), dp(4), dp(6));
            LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(0, -2, 1);
            p.setMargins(dp(3), dp(3), dp(3), dp(3));
            r.addView(out[i], p);
            actions.add(out[i]);
        }
        root.addView(r);
        return out;
    }

    TextView stat(LinearLayout r, String name) {
        LinearLayout c = new LinearLayout(this);
        c.setOrientation(LinearLayout.VERTICAL);
        TextView v = label("–", 20, R.color.text);
        v.setTypeface(Typeface.create("sans-serif-medium", Typeface.NORMAL));
        v.setFontFeatureSettings("tnum");
        v.setMaxLines(1);
        c.addView(v);
        c.addView(label(name, 12, R.color.soft));
        r.addView(c, new LinearLayout.LayoutParams(0, -2, 1));
        return v;
    }

    @Override protected void onCreate(Bundle b) {
        super.onCreate(b);
        power = getSystemService(PowerManager.class);
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setPadding(dp(12), dp(8), dp(12), dp(8));
        root.setBackgroundColor(color(R.color.bg));

        versionTabs = tabs(root, "Version", java.util.Arrays.copyOf(VERSIONS, ON_SCREEN), i -> { version = i; choose(); });
        modelTabs = tabs(root, "Modèle", MODELS, i -> { model = i; choose(); });

        LinearLayout stats = row();
        stats.setBackground(box(R.color.card, 14));
        stats.setPadding(dp(14), dp(10), dp(6), dp(10));
        first = stat(stats, "premier mot");
        speed = stat(stats, "tokens/s");
        temp = stat(stats, "batterie");
        heat = stat(stats, "chauffe*");
        LinearLayout.LayoutParams sp = new LinearLayout.LayoutParams(-1, -2);
        sp.setMargins(0, dp(6), 0, 0);
        root.addView(stats, sp);
        state = label("* 100 % : Android ralentit fortement le téléphone.", 12, R.color.soft);
        state.setPadding(dp(4), dp(4), dp(4), dp(4));
        root.addView(state);

        chat = new LinearLayout(this);
        chat.setOrientation(LinearLayout.VERTICAL);
        scroll = new ScrollView(this);
        scroll.addView(chat);
        root.addView(scroll, new LinearLayout.LayoutParams(-1, 0, 1));

        LinearLayout chips = row();
        for (int i = 0; i < SIZES.length; i++) {
            final String id = SIZES[i];
            add(chips, button(SIZE_NAMES[i], () -> input.setText(asset(id))));
        }
        root.addView(sideways(chips));

        LinearLayout acts = row();
        add(acts, button("Comparer", this::compare));
        add(acts, button(HEAT_RUNS + " de suite", this::heatRuns));
        add(acts, button("Nouvelle discussion", this::newChat));
        LinearLayout.LayoutParams hp = new LinearLayout.LayoutParams(-2, -2);
        hp.setMargins(dp(3), dp(3), dp(3), dp(3));
        acts.addView(button("Historique", this::history), hp);
        root.addView(sideways(acts));

        LinearLayout bottom = row();
        bottom.setGravity(Gravity.BOTTOM);
        input = new EditText(this);
        input.setHint("Écris ou choisis un texte");
        input.setTextSize(16);
        input.setTextColor(color(R.color.text));
        input.setHintTextColor(color(R.color.soft));
        input.setMaxLines(3);
        input.setBackground(box(R.color.card, 14));
        input.setPadding(dp(14), dp(12), dp(14), dp(12));
        bottom.addView(input, new LinearLayout.LayoutParams(0, -2, 1));
        send = button("Envoyer", this::onSend);
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-2, -2);
        p.setMargins(dp(8), 0, 0, 0);
        bottom.addView(send, p);
        root.addView(bottom);
        setContentView(root);

        choose();
        refresh();
        ui.post(ticker);
        ui.post(() -> onNewIntent(getIntent()));
    }

    void add(LinearLayout r, View v) {
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-2, -2);
        p.setMargins(dp(3), dp(3), dp(3), dp(3));
        r.addView(v, p);
        actions.add(v);
    }

    View sideways(View v) {
        HorizontalScrollView h = new HorizontalScrollView(this);
        h.setHorizontalScrollBarEnabled(false);
        h.addView(v);
        return h;
    }

    void choose() {
        for (int i = 0; i < ON_SCREEN; i++) mark(versionTabs[i], i == version);
        for (int i = 0; i < MODELS.length; i++) mark(modelTabs[i], i == model);
    }

    void mark(TextView t, boolean on) {
        t.setBackground(box(on ? R.color.accent : R.color.card, 12));
        t.setTextColor(color(on ? R.color.onaccent : R.color.text));
        t.setSelected(on);
    }

    void refresh() {
        send.setText(busy ? "Arrêter" : "Envoyer");
        mark(send, true);
        for (View v : actions) { v.setEnabled(!busy); v.setAlpha(busy ? 0.45f : 1f); }
        if (busy) getWindow().addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
        else getWindow().clearFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON);
    }

    TextView bubble(String s, boolean mine) {
        TextView t = label(s, 16, R.color.text);
        t.setLineSpacing(0, 1.15f);
        t.setBackground(box(mine ? R.color.mine : R.color.card, 14));
        t.setPadding(dp(14), dp(10), dp(14), dp(10));
        LinearLayout.LayoutParams p = new LinearLayout.LayoutParams(-1, -2);
        p.setMargins(mine ? dp(36) : 0, dp(5), mine ? 0 : dp(12), dp(5));
        chat.addView(t, p);
        if (mine) {
            t.setMaxLines(4);
            t.setEllipsize(android.text.TextUtils.TruncateAt.END);
            t.setOnClickListener(v -> t.setMaxLines(t.getMaxLines() == 4 ? 1000 : 4));
        } else {
            t.setTextIsSelectable(true);
        }
        down();
        return t;
    }

    void note(String s) {
        TextView t = label(s, 13, R.color.soft);
        t.setPadding(dp(4), dp(4), dp(4), dp(8));
        chat.addView(t);
        down();
    }

    void down() { scroll.post(() -> scroll.scrollTo(0, chat.getHeight())); }

    // ---------- heat ----------

    float batteryTemp() {
        Intent i = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        return i == null ? 0 : i.getIntExtra(BatteryManager.EXTRA_TEMPERATURE, 0) / 10f;
    }

    long freeMemory() {
        ActivityManager.MemoryInfo mi = new ActivityManager.MemoryInfo();
        getSystemService(ActivityManager.class).getMemoryInfo(mi);
        return mi.availMem;
    }

    boolean charging() {
        Intent i = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        return i != null && i.getIntExtra(BatteryManager.EXTRA_PLUGGED, 0) != 0;
    }

    float headroom = Float.NaN;
    int tick = 0;
    final Runnable ticker = new Runnable() {
        @Override public void run() {
            if (tick++ % 20 == 0) { // every 2 s: Android refuses more than one reading per second
                float t = batteryTemp();
                temp.setText(String.format(Locale.FRANCE, "%.1f °C", t));
                float h = power.getThermalHeadroom(0);
                if (!Float.isNaN(h)) headroom = h;
                heat.setText(Float.isNaN(headroom) ? "–" : Math.round(headroom * 100) + " %");
                if (busy && !stop && freeMemory() < MIN_FREE) { stop = true; Log.i("banc", "stop: memory"); note("Arrêt : il reste moins de 3,5 Go de mémoire. Ferme d'autres applis."); }
                if (busy && t >= MAX_TEMP && !stop) { stop = true; Log.i("banc", "stop: heat"); note("Arrêt : la batterie a atteint " + Math.round(t) + " °C."); }
            }
            if (waitSince > 0) first.setText(seconds(SystemClock.elapsedRealtime() - waitSince));
            ui.postDelayed(this, 100);
        }
    };

    static String seconds(double ms) { return String.format(Locale.FRANCE, "%.1f s", ms / 1000); }
    static String rate(double v) { return String.format(Locale.FRANCE, "%.1f", v); }

    // ---------- actions ----------

    String asset(String id) {
        try (InputStream in = getAssets().open(id + ".txt")) {
            return new String(in.readAllBytes(), StandardCharsets.UTF_8).trim();
        } catch (IOException e) { return ""; }
    }

    void onSend() {
        if (busy) { stop = true; Log.i("banc", "stop: button"); state.setText("Arrêt après ce token…"); return; }
        String text = take();
        if (text == null) return;
        final int v = version, m = model;
        job(() -> one(v, m, text, false));
    }

    /** Same question to the official version and to ours, each in a new discussion. The order alternates. */
    void compare() {
        String text = take();
        if (text == null) return;
        final int ours = version == 0 ? 1 : version, m = model;
        final boolean mf = masterFirst;
        masterFirst = !masterFirst;
        job(() -> {
            Result a = one(mf ? 0 : ours, m, text, true);
            if (a == null || stop) return;
            Result b = one(mf ? ours : 0, m, text, true);
            if (b == null || stop) return;
            Result off = mf ? a : b, our = mf ? b : a;
            say(String.format(Locale.FRANCE, "%s : %.1f tokens/s. %s : %.1f tokens/s (%+.0f %%).\nPremier mot : %s contre %s.\nTextes identiques : %s.",
                VERSIONS[0], off.tps, VERSIONS[ours], our.tps, 100 * (our.tps / off.tps - 1), seconds(off.ttft), seconds(our.ttft),
                off.text.equals(our.text) ? "oui" : ours == 2 ? "non, sans doute à cause d'arrondis différents avec « Tout »" : "non"));
        });
    }

    /** The same question several times in a row, to see whether heat slows the phone down. */
    void heatRuns() {
        String text = take();
        if (text == null) return;
        final int v = version, m = model;
        job(() -> {
            StringBuilder s = new StringBuilder("Vitesse au fil des réponses :");
            for (int i = 1; i <= HEAT_RUNS; i++) {
                Result r = one(v, m, text, true);
                if (r == null) return;
                s.append(String.format(Locale.FRANCE, "\n%d. %.1f tokens/s, premier mot %s, batterie %.1f °C", i, r.tps, seconds(r.ttft), r.temp1));
                if (stop) break;
            }
            say(s.toString());
        });
    }

    String take() {
        String text = input.getText().toString().trim();
        if (text.isEmpty()) { state.setText("Choisis d'abord un texte, ou écris le tien."); return null; }
        float t = batteryTemp();
        if (t >= MAX_TEMP) { state.setText("Téléphone trop chaud (" + Math.round(t) + " °C). Laisse-le refroidir."); return null; }
        input.setText("");
        getSystemService(android.view.inputmethod.InputMethodManager.class).hideSoftInputFromWindow(input.getWindowToken(), 0);
        return text;
    }

    void newChat() {
        chat.removeAllViews();
        speed.setText("–");
        first.setText("–");
        worker.execute(() -> { if (handle != 0) engine.reset(handle); });
    }

    void job(Runnable r) {
        busy = true;
        stop = false;
        refresh();
        worker.execute(() -> {
            try { r.run(); } catch (Throwable e) {
                Log.e("banc", "job", e);
                say("Problème : " + e.getMessage());
            }
            ui.post(() -> { waitSince = 0; busy = false; state.setText("Prêt."); refresh(); });
        });
    }

    void say(String s) { ui.post(() -> note(s)); Log.i("banc", s); }

    /** The GPU driver keeps some memory after a version change: only a new process gives it back. */
    void offerRestart() {
        new AlertDialog.Builder(this).setMessage("Changer plusieurs fois de version a rempli la mémoire. Relancer l'appli la libère. L'historique est conservé.")
            .setNegativeButton("Plus tard", null)
            .setPositiveButton("Relancer", (d, w) -> startActivity(new Intent(this, RestartActivity.class).putExtra("pid", android.os.Process.myPid())))
            .show();
    }

    // ---------- worker thread ----------

    File modelFile(int m) {
        String name = "Qwen3-0.6B-" + MODELS[m] + ".gguf";
        File[] places = { new File(getExternalFilesDir(null), name), new File("/data/local/tmp/qwen3_20261228", name) };
        for (File f : places) if (f.canRead()) return f;
        throw new IllegalStateException("modèle " + name + " introuvable sur le téléphone.");
    }

    void load(int v, int m) {
        if (handle != 0 && v == loadedVersion && m == loadedModel) return;
        if (handle != 0) { engine.free(handle); handle = 0; }
        long free = freeMemory();
        if (free < START_FREE) {
            if (loads > 0) {
                ui.post(this::offerRestart);
                throw new IllegalStateException("plus assez de mémoire pour changer de version. Il faut relancer l'appli.");
            }
            throw new IllegalStateException(String.format(Locale.FRANCE, "il reste %.1f Go de mémoire, il en faut 4,6. Ferme d'autres applis ou redémarre le téléphone.", free / 1e9));
        }
        final boolean firstTime = !seen[v];
        ui.post(() -> state.setText(firstTime ? "Premier chargement de cette version : environ 35 secondes…" : "Chargement du modèle…"));
        engine = v == 0 ? new EngineMaster() : v == 1 ? new EngineReads() : v == 2 ? new EngineAll() : v == 3 ? new EngineOff() : new EnginePr1();
        handle = engine.load(modelFile(m).getPath().getBytes(StandardCharsets.UTF_8), N_CTX, N_THREADS, v == 2 || v == 3);
        loadedVersion = v;
        loadedModel = m;
        cold = true;
        seen[v] = true;
        loads++;
        Log.i("banc", "loaded " + VERSION_IDS[v] + " " + MODELS[m] + " on " + engine.device());
    }

    Result one(int v, int m, String text, boolean fresh) {
        load(v, m);
        if (fresh && cold) {
            ui.post(() -> state.setText("Préparation du GPU, non mesurée…"));
            engine.reset(handle);
            engine.run(handle, asset("p500").getBytes(StandardCharsets.UTF_8), 4, piece -> !stop);
            cold = false;
        }
        if (fresh) engine.reset(handle);
        final Result r = new Result();
        r.version = v;
        r.cold = cold;
        r.temp0 = batteryTemp();
        final TextView[] out = new TextView[1];
        ui.post(() -> {
            bubble(text, true);
            note(VERSIONS[v] + " · " + MODELS[m] + " · " + engine.device());
            speed.setText("–");
            state.setText("Lecture du texte…");
            waitSince = SystemClock.elapsedRealtime();
        });

        final ByteArrayOutputStream bytes = new ByteArrayOutputStream();
        final int[] n = { 0 };
        final long[] t0 = { 0 };
        final boolean[] drawing = { false };
        double[] s = engine.run(handle, text.getBytes(StandardCharsets.UTF_8), MAX_ANSWER, piece -> {
            long now = SystemClock.elapsedRealtimeNanos();
            if (n[0]++ == 0) t0[0] = now;
            final double tps = n[0] > 1 ? (n[0] - 1) * 1e9 / (now - t0[0]) : 0;
            final String all;
            synchronized (bytes) { bytes.write(piece, 0, piece.length); all = readable(bytes.toByteArray()); }
            synchronized (drawing) { if (drawing[0]) return !stop; drawing[0] = true; }
            ui.post(() -> {
                synchronized (drawing) { drawing[0] = false; }
                waitSince = 0;
                if (out[0] == null) { out[0] = bubble("", false); state.setText("Réponse en cours…"); }
                out[0].setText(all);
                if (tps > 0) speed.setText(rate(tps));
                down();
            });
            return !stop;
        });
        cold = false;
        r.prompt = (int) s[0];
        r.gen = (int) s[1];
        r.ttft = s[2];
        r.tps = s[1] > 1 ? (s[1] - 1) * 1000 / s[3] : 0;
        r.temp1 = batteryTemp();
        r.text = readable(bytes.toByteArray());
        ui.post(() -> {
            waitSince = 0;
            if (out[0] == null) out[0] = bubble("", false);
            out[0].setText(r.text);
            first.setText(seconds(r.ttft));
            speed.setText(rate(r.tps));
            note(String.format(Locale.FRANCE, "%d tokens lus, premier mot en %s, puis %d tokens à %.1f tokens/s. Batterie %.1f → %.1f °C.%s",
                r.prompt, seconds(r.ttft), r.gen, r.tps, r.temp0, r.temp1, r.cold ? " Première question après le chargement." : ""));
        });
        save(r, m, (int) s[4]);
        return r;
    }

    /** Text without a character whose last bytes have not arrived yet. */
    static String readable(byte[] b) {
        int n = b.length, i = n - 1;
        while (i >= 0 && n - i < 4 && (b[i] & 0xC0) == 0x80) i--;
        if (i >= 0) {
            int c = b[i] & 0xFF, need = c >= 0xF0 ? 4 : c >= 0xE0 ? 3 : c >= 0xC0 ? 2 : 1;
            if (n - i < need) n = i;
        }
        return new String(b, 0, n, StandardCharsets.UTF_8);
    }

    // ---------- history ----------

    File historyFile() { return new File(getExternalFilesDir(null), "essais.csv"); }

    void save(Result r, int m, int context) {
        File f = historyFile();
        java.util.zip.CRC32 crc = new java.util.zip.CRC32();
        crc.update(r.text.getBytes(StandardCharsets.UTF_8));
        Log.i("banc", "answer " + r.text.replace('\n', ' '));
        String line = (f.exists() ? "" : "date;version;modele;tokens_lus;contexte;premier_mot_ms;tokens_ecrits;tokens_s;batterie_debut;batterie_fin;chauffe;etat_thermique;branche;apres_chargement;crc_reponse\n")
            + String.format(Locale.ROOT, "%s;%s;%s;%d;%d;%.0f;%d;%.2f;%.1f;%.1f;%.2f;%d;%b;%b;%08x\n", new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.ROOT).format(new Date()),
                VERSION_IDS[r.version], MODELS[m], r.prompt, context, r.ttft, r.gen, r.tps, r.temp0, r.temp1, headroom, power.getCurrentThermalStatus(), charging(), r.cold, crc.getValue());
        try (FileOutputStream o = new FileOutputStream(f, true)) { o.write(line.getBytes(StandardCharsets.UTF_8)); }
        catch (IOException e) { Log.e("banc", "history", e); }
        Log.i("banc", "result " + line.trim());
    }

    void history() {
        StringBuilder s = new StringBuilder();
        String raw = "";
        try {
            raw = new String(Files.readAllBytes(historyFile().toPath()), StandardCharsets.UTF_8);
            String[] lines = raw.trim().split("\n");
            for (int i = lines.length - 1; i > 0 && i > lines.length - 41; i--) {
                String[] c = lines[i].split(";");
                int v = java.util.Arrays.asList(VERSION_IDS).indexOf(c[1]);
                s.append(String.format(Locale.FRANCE, "%s · %s · %s\n%s tokens lus, premier mot %s, %s tokens/s, %s → %s °C\n\n",
                    c[0].substring(5, 16), v < 0 ? c[1] : VERSIONS[v], c[2], c[3], seconds(Double.parseDouble(c[5])), rate(Double.parseDouble(c[7])), c[8], c[9]));
            }
        } catch (IOException e) { s.append("Aucun essai pour l'instant."); }
        final String copy = raw;
        new AlertDialog.Builder(this).setTitle("Historique").setMessage(s.toString().trim())
            .setPositiveButton("Fermer", null)
            .setNeutralButton("Copier", (d, w) -> getSystemService(ClipboardManager.class).setPrimaryClip(ClipData.newPlainText("historique", copy)))
            .show();
    }

    // ---------- start from adb: am start -n local.banc/.MainActivity --es do compare --es prompt p1000 --ei version 1 --ei model 0 ----------

    @Override protected void onNewIntent(Intent i) {
        super.onNewIntent(i);
        if (i == null || !i.hasExtra("do")) return;
        if (busy) { Log.w("banc", "busy, ignored: " + i.getStringExtra("do")); return; }
        version = Math.floorMod(i.getIntExtra("version", version), VERSIONS.length);
        model = Math.floorMod(i.getIntExtra("model", model), MODELS.length);
        choose();
        if (i.hasExtra("prompt")) input.setText(asset(i.getStringExtra("prompt")));
        switch (String.valueOf(i.getStringExtra("do"))) {
            case "send": onSend(); break;
            case "compare": compare(); break;
            case "run": { // one measured answer in a new discussion, after the unmeasured warm-up
                String text = take();
                final int v = version, m = model;
                if (text != null) job(() -> { one(v, m, text, true); Log.i("banc", "run done"); });
                break;
            }
            case "heat": heatRuns(); break;
            case "new": newChat(); break;
            default: break;
        }
        i.removeExtra("do");
    }

    @Override protected void onDestroy() {
        ui.removeCallbacksAndMessages(null);
        stop = true;
        worker.execute(() -> { if (handle != 0) { engine.free(handle); handle = 0; } });
        worker.shutdown();
        super.onDestroy();
    }
}
