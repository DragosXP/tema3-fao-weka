import os
import re
import glob
import time
import shutil
import subprocess
import pandas as pd

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARFF_DIR = os.path.join(BASE_DIR, "data_arff")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUT_DIR = os.path.join(RESULTS_DIR, "weka_outputs")
os.makedirs(OUT_DIR, exist_ok=True)

TIMEOUT_SEC = 180
JAVA_HEAP = "-Xmx4g"
RULE_LINE_RE = re.compile(r"^\s*\d+\.\s+.*==>", flags=re.MULTILINE)


def find_weka_and_java():
    """Gaseste weka.jar si java.exe (prefera JRE-ul din Weka)."""
    weka_candidates = [
        r"C:\Program Files\Weka-3-8-6\weka.jar",
        r"C:\Program Files\Weka-3-8-5\weka.jar",
        r"C:\Program Files\Weka-3-9-6\weka.jar",
    ] + glob.glob(r"C:\Program Files\Weka*\weka.jar") + glob.glob(r"C:\Program Files (x86)\Weka*\weka.jar")

    weka_jar = next((p for p in weka_candidates if os.path.isfile(p)), None)
    if not weka_jar:
        raise FileNotFoundError(
            "Nu am gasit weka.jar. Pune calea manual in find_weka_and_java()."
        )

    weka_dir = os.path.dirname(weka_jar)
    bundled_java = glob.glob(os.path.join(weka_dir, "jre*", "bin", "java.exe"))
    java_exe = bundled_java[0] if bundled_java else shutil.which("java")
    if not java_exe:
        raise FileNotFoundError("Nu am gasit java.exe.")

    return java_exe, weka_jar


def run_weka_cmd(java_exe, weka_jar, algo_class, arff_path, extra_args):
    cmd = [java_exe, JAVA_HEAP, "-cp", weka_jar, algo_class] + extra_args + ["-t", arff_path]
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=TIMEOUT_SEC,
            encoding="utf-8",
            errors="replace",
        )
        elapsed = time.perf_counter() - t0
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        combined = stdout + "\n" + stderr
        if proc.returncode != 0:
            if "OutOfMemoryError" in combined:
                return elapsed, "OOM", 0, combined
            lines = combined.strip().splitlines()
            short_err = lines[-1] if lines else f"Exit code {proc.returncode}"
            return elapsed, f"ERROR: {short_err}", 0, combined

        n_rules = len(RULE_LINE_RE.findall(stdout))
        if n_rules == 0 or "No rules found" in stdout:
            return elapsed, "NO_RULES", 0, stdout
        return elapsed, "OK", n_rules, stdout
    except subprocess.TimeoutExpired:
        return float(TIMEOUT_SEC), f"TIMEOUT (>{TIMEOUT_SEC}s)", 0, ""


def main():
    java_exe, weka_jar = find_weka_and_java()
    print(f"Java: {java_exe}")
    print(f"Weka: {weka_jar}\n")

    # Benchmark FP-Growth vs Apriori: -U 1.0 si delta = 1.0 - sup ca sa forteze pragul sup
    benchmark_plan = [
        ("Romania", "romania_food_baskets.arff", [0.40, 0.30, 0.25, 0.20], 0.80),
        ("Bangladesh", "bangladesh_food_baskets.arff", [0.50, 0.35, 0.25, 0.20], 0.85),
        ("Argentina", "argentina_food_baskets.arff", [0.20, 0.15, 0.10, 0.08], 0.50),
    ]

    rows = []
    for country, arff_name, supports, min_conf in benchmark_plan:
        arff_path = os.path.join(ARFF_DIR, arff_name)
        for sup in supports:
            delta = round(1.0 - sup, 4)
            low_m = round(sup - 0.0001, 4)

            fp_args = [
                "-P", "2", "-I", "-1", "-N", "20", "-T", "0",
                "-C", str(min_conf), "-D", str(delta), "-U", "1.0", "-M", str(low_m),
            ]
            t_fp, st_fp, r_fp, _ = run_weka_cmd(
                java_exe, weka_jar, "weka.associations.FPGrowth", arff_path, fp_args
            )

            ap_args = [
                "-N", "20", "-T", "0", "-C", str(min_conf),
                "-D", str(delta), "-U", "1.0", "-M", str(low_m),
                "-S", "-1.0", "-c", "-1", "-Z",
            ]
            t_ap, st_ap, r_ap, _ = run_weka_cmd(
                java_exe, weka_jar, "weka.associations.Apriori", arff_path, ap_args
            )

            speedup = round(t_ap / t_fp, 2) if (st_fp == "OK" and st_ap == "OK" and t_fp > 0) else None
            print(
                f"{country:10s} | minSup={sup:.2f} | "
                f"FP-Growth: {t_fp:6.2f}s ({st_fp}, {r_fp} rules) | "
                f"Apriori: {t_ap:6.2f}s ({st_ap}, {r_ap} rules) | Speedup: {speedup}x"
            )

            rows.append({
                "Tara": country,
                "minSupport": sup,
                "minConfidence": min_conf,
                "FPGrowth_sec": round(t_fp, 3),
                "FPGrowth_rules": r_fp,
                "FPGrowth_status": st_fp,
                "Apriori_sec": round(t_ap, 3),
                "Apriori_rules": r_ap,
                "Apriori_status": st_ap,
                "Speedup_x": speedup,
            })

    df_bench = pd.DataFrame(rows)
    bench_csv = os.path.join(RESULTS_DIR, "benchmark_times.csv")
    df_bench.to_csv(bench_csv, index=False)
    print(f"\nTabel benchmark salvat in: {bench_csv}")

    # Export reguli FP-Growth (-U 1.0, -D 0.05, ca in Explorer)
    rule_exports = [
        ("romania_fpgrowth_conf.txt", "romania_food_baskets.arff", 0.25, 0, 0.80),
        ("romania_fpgrowth_lift.txt", "romania_food_baskets.arff", 0.20, 1, 1.50),
        ("bangladesh_fpgrowth_conf.txt", "bangladesh_food_baskets.arff", 0.25, 0, 0.85),
        ("bangladesh_fpgrowth_lift.txt", "bangladesh_food_baskets.arff", 0.20, 1, 1.15),
        ("argentina_fpgrowth_conf.txt", "argentina_food_baskets.arff", 0.10, 0, 0.50),
        ("argentina_fpgrowth_lift.txt", "argentina_food_baskets.arff", 0.10, 1, 1.25),
    ]

    print("\nSalvare reguli FP-Growth din Weka...")
    for fname, arff_name, sup, metric_type, min_metric in rule_exports:
        arff_path = os.path.join(ARFF_DIR, arff_name)
        fp_args = [
            "-P", "2", "-I", "-1", "-N", "20", "-T", str(metric_type),
            "-C", str(min_metric), "-D", "0.05", "-U", "1.0", "-M", str(sup),
        ]
        _, status, n_rules, out = run_weka_cmd(
            java_exe, weka_jar, "weka.associations.FPGrowth", arff_path, fp_args
        )
        out_path = os.path.join(OUT_DIR, fname)
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(out)
        print(f"  {fname:32s} -> {status} ({n_rules} rules)")


if __name__ == "__main__":
    main()