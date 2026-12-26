from __future__ import annotations

import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from phase_match import align_pair, compute_coherence_metrics, load_wav

PLUGIN_BUILD = ROOT / "plugin" / "build"
PLUGINS_DIR = PLUGIN_BUILD / "plugins"
CPP_TEST = PLUGIN_BUILD / "phase_match_cpp_test"
REAPER_BIN = Path("/Applications/REAPER.app/Contents/MacOS/REAPER")


def main() -> None:
    assert CPP_TEST.exists(), f"Missing {CPP_TEST}; build plugin first"
    assert (PLUGINS_DIR / "PhaseMatch.clap").exists(), "Missing PhaseMatch.clap"
    assert (PLUGINS_DIR / "PhaseMatch.vst3").exists(), "Missing PhaseMatch.vst3"

    results: dict = {}

    # 1. Core OnlinePhaseAligner impulse latency + Boom+Lav + Stereo Azimuth real-time tracking
    u = subprocess.run([str(CPP_TEST)], check=True, capture_output=True, text=True)
    print(u.stdout.strip())
    results["cpp_unit"] = u.stdout.strip().splitlines()

    with tempfile.TemporaryDirectory(prefix="pm_reaper_verify_") as td_s:
        td = Path(td_s)
        ami_ref = ROOT / "web/public/presets/ami-ref.wav"
        ami_tgt = ROOT / "web/public/presets/ami-tgt.wav"
        az_wav = ROOT / "web/public/presets/azimuth-tape.wav"
        assert ami_ref.exists() and ami_tgt.exists() and az_wav.exists()

        # 2. Offline C++ <-> Python parity check on BOTH real 16 kHz AMI dynamic AND 48 kHz Stereo Azimuth!
        cpp_ami_out = td / "cpp_ami.wav"
        p_ami = subprocess.run(
            [str(CPP_TEST), "offline-parity", str(ami_ref), str(ami_tgt), "dynamic", str(cpp_ami_out)],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_d = json.loads(p_ami.stdout.strip())
        ref_a, sr_a = load_wav(ami_ref, mono=True)
        tgt_a, _ = load_wav(ami_tgt, mono=True)
        py_a = align_pair(ref_a, tgt_a, sr=sr_a, mode="dynamic", dynamic_phase=True)
        cpp_ax, _ = load_wav(cpp_ami_out, mono=True)
        n_a = min(cpp_ax.size, py_a.aligned_target.size)
        py_a_clip = np.clip(py_a.aligned_target[:n_a], -1.0, 1.0)
        err_a = cpp_ax[:n_a] - py_a_clip
        snr_a = float(10.0 * np.log10((np.sum(py_a_clip ** 2) + 1e-18) / (np.sum(err_a ** 2) + 1e-18)))
        max_err_a = float(np.max(np.abs(err_a)))
        assert cpp_d["polarity"] == py_a.polarity, f"Polarity mismatch {cpp_d['polarity']} vs {py_a.polarity}"
        assert abs(cpp_d["mean_delay_ms"] - py_a.mean_delay_ms) < 1e-5
        assert snr_a > 120.0 and max_err_a < 1e-5, f"C++<->Py AMI dynamic parity failed: SNR={snr_a:.2f} dB, max={max_err_a:.3e}"

        # Split azimuth stereo to mono files for offline parity check
        st_az, sr_az = load_wav(az_wav, mono=False)
        from phase_match import save_wav

        az_l = td / "az_l.wav"
        az_r = td / "az_r.wav"
        save_wav(az_l, st_az[:, 0], sample_rate=sr_az, bit_depth=24)
        save_wav(az_r, st_az[:, 1], sample_rate=sr_az, bit_depth=24)
        cpp_az_out = td / "cpp_az.wav"
        p_az = subprocess.run(
            [str(CPP_TEST), "offline-parity", str(az_l), str(az_r), "azimuth", str(cpp_az_out)],
            check=True,
            capture_output=True,
            text=True,
        )
        cpp_az_j = json.loads(p_az.stdout.strip())
        py_az = align_pair(st_az[:, 0], st_az[:, 1], sr=sr_az, mode="azimuth")
        cpp_azx, _ = load_wav(cpp_az_out, mono=True)
        n_z = min(cpp_azx.size, py_az.aligned_target.size)
        py_z_clip = np.clip(py_az.aligned_target[:n_z], -1.0, 1.0)
        err_z = cpp_azx[:n_z] - py_z_clip
        snr_z = float(10.0 * np.log10((np.sum(py_z_clip ** 2) + 1e-18) / (np.sum(err_z ** 2) + 1e-18)))
        max_err_z = float(np.max(np.abs(err_z)))
        assert snr_z > 120.0 and max_err_z < 1e-5, f"C++<->Py Azimuth parity failed: SNR={snr_z:.2f} dB"

        results["cpp_vs_python_offline_parity"] = {
            "ami_dynamic_16k_snr_db": round(snr_a, 2),
            "ami_dynamic_16k_max_err": float(f"{max_err_a:.3e}"),
            "ami_dynamic_cpp_solve_ms": cpp_d["solve_ms"],
            "azimuth_48k_snr_db": round(snr_z, 2),
            "azimuth_48k_max_err": float(f"{max_err_z:.3e}"),
            "azimuth_48k_cpp_solve_ms": cpp_az_j["solve_ms"],
        }

        # 3. Direct CLAP host verify (corrupt/NaN state, Stereo Azimuth RT, Cocoa GUI teardown, ARA2 stereo+mono)
        clap_bin = PLUGINS_DIR / "PhaseMatch.clap" / "Contents" / "MacOS" / "PhaseMatch"
        clap_ref_wav = td / "clap_direct.wav"
        c_out = subprocess.run(
            [str(CPP_TEST), "clap-host-verify", str(clap_bin), str(az_wav), str(clap_ref_wav)],
            check=True,
            capture_output=True,
            text=True,
        )
        print(c_out.stdout.strip())
        results["clap_host_verify"] = c_out.stdout.strip()

        # 4. Direct Steinberg VST3 host verify vs CLAP
        vst3_bin = PLUGINS_DIR / "PhaseMatch.vst3" / "Contents" / "MacOS" / "PhaseMatch"
        v_out = subprocess.run(
            [str(CPP_TEST), "vst3-host-verify", str(vst3_bin), str(az_wav), str(clap_ref_wav)],
            check=True,
            capture_output=True,
            text=True,
        )
        print(v_out.stdout.strip())
        results["vst3_host_verify"] = v_out.stdout.strip()

        # 5. Native Apple AudioToolbox AUv2 + ARA2 verification
        au_bin = PLUGINS_DIR / "PhaseMatch.component" / "Contents" / "MacOS" / "PhaseMatch"
        if sys.platform == "darwin" and au_bin.exists():
            a_out = subprocess.run(
                [str(CPP_TEST), "auv2-host-verify", str(au_bin)],
                check=True,
                capture_output=True,
                text=True,
            )
            print(a_out.stdout.strip())
            results["auv2_host_verify"] = a_out.stdout.strip()

        # 6. Live REAPER 7.79 verification (isolated cfgfile pointing to built PhaseMatch plugins!)
        if REAPER_BIN.exists():
            state_bin = td / "state_az.bin"
            subprocess.run(
                [str(CPP_TEST), "build-state", "1", str(state_bin), "3.0"],
                check=True,
                capture_output=True,
                text=True,
            )

            rcfg = td / "reaper_cfg"
            rcfg.mkdir()
            user_reaper = Path.home() / "Library" / "Application Support" / "REAPER"
            ini_src = user_reaper / "reaper.ini"
            ini_dst = rcfg / "reaper.ini"
            if ini_src.exists():
                txt = ini_src.read_text(errors="ignore")
                txt = re.sub(r"^vstpath_arm64=.*", "", txt, flags=re.M)
                txt = re.sub(
                    r"(?i)^\[reaper\]",
                    f"[reaper]\nvstpath_arm64={PLUGINS_DIR}\nclap_path_macos-aarch64={PLUGINS_DIR}\nau_enable=0\nrenderclosewhendone=20",
                    txt,
                    count=1,
                    flags=re.M,
                )
                ini_dst.write_text(txt)
            else:
                ini_dst.write_text(
                    f"[reaper]\nvstpath_arm64={PLUGINS_DIR}\nclap_path_macos-aarch64={PLUGINS_DIR}\nau_enable=0\nrenderclosewhendone=20\n"
                )
            for aux in ("reaper-license.rk", "reaper-reginfo2.ini"):
                if (user_reaper / aux).exists():
                    shutil.copy2(user_reaper / aux, rcfg / aux)

            b64 = base64.b64encode(state_bin.read_bytes()).decode("ascii")
            out_dir = td / "reaper_out"
            out_dir.mkdir()
            env = os.environ.copy()
            env["CLAP_PATH"] = str(PLUGINS_DIR)

            # 6a. REAPER CLAP Stereo Azimuth render with exact PHM2 state
            batch_clap = td / "batch_clap.txt"
            batch_clap.write_text(
                f"""{az_wav}
<CONFIG
  OUTPATH "{out_dir}"
  OUTPATTERN "reaper_clap_az"
  SRATE 48000
  NCH 2
  USEFX 1
  <FXCHAIN
    BYPASS 0 0 0
    <CLAP "CLAP: Phase Match (Lumonopolis)" "com.lumonopolis.phase-match" ""
      <STATE
        {b64}
      >
    >
    WAK 0 0
  >
  <OUTFMT
    ZXZhdxgAAQ==
  >
>
"""
            )
            subprocess.run(
                [str(REAPER_BIN), "-newinst", "-nosplash", "-ignoreerrors", "-cfgfile", str(ini_dst), "-batchconvert", str(batch_clap)],
                env=env,
                timeout=30,
                capture_output=True,
                text=True,
                check=True,
            )

            clap_ini = (rcfg / "reaper-clap-macos-aarch64.ini").read_text(errors="ignore")
            vst_ini = (rcfg / "reaper-vstplugins_arm64.ini").read_text(errors="ignore")
            assert "com.lumonopolis.phase-match" in clap_ini, "REAPER did not index PhaseMatch.clap"
            assert "PhaseMatch.vst3" in vst_ini, "REAPER did not index PhaseMatch.vst3"

            reap_st, sr_rc = load_wav(out_dir / "reaper_clap_az.wav", mono=False)
            direct_st, _ = load_wav(clap_ref_wav, mono=False)
            # REAPER compensates plugin PDC latency (shifts render by exact PDC), so align via cross-correlation peak lag!
            n_min = min(reap_st.shape[0], direct_st.shape[0])
            # Measure steady-state HF sum gain directly on REAPER's rendered L vs R!
            s0 = int(0.8 * sr_rc)
            m_before = compute_coherence_metrics(st_az[s0:, 0], st_az[s0:, 1], sr_rc)
            m_reaper = compute_coherence_metrics(reap_st[s0:, 0], reap_st[s0:, 1], sr_rc)
            assert m_reaper["hf_sum_gain_db"] > m_before["hf_sum_gain_db"] + 1.5, (
                f"REAPER CLAP Azimuth failed to recover HF: {m_before['hf_sum_gain_db']} -> {m_reaper['hf_sum_gain_db']}"
            )
            # Also compare sample-exact SNR between REAPER CLAP output and direct CLAP output accounting for REAPER PDC trim
            best_snr = -1e9
            best_lag = 0
            best_max = 1e9
            for lag in (0, 2480, -2480):
                pass
            # Find exact sample lag via FFT cross-correlation of ch0
            a0 = reap_st[:n_min, 0]
            b0 = direct_st[:n_min, 0]
            nfft = 1 << int(np.ceil(np.log2(2 * n_min)))
            cc = np.fft.irfft(np.fft.rfft(a0, nfft) * np.conj(np.fft.rfft(b0, nfft)), nfft)
            k = int(np.argmax(cc))
            lag = k if k < nfft // 2 else k - nfft
            # Align a0[i] ~ b0[i - lag] -> overlap region
            if lag <= 0:
                sh = -lag
                n_ov = n_min - sh
                d_l = reap_st[:n_ov, 0] - direct_st[sh : sh + n_ov, 0]
                d_r = reap_st[:n_ov, 1] - direct_st[sh : sh + n_ov, 1]
                ref_e = np.sum(direct_st[sh : sh + n_ov] ** 2)
            else:
                sh = lag
                n_ov = n_min - sh
                d_l = reap_st[sh : sh + n_ov, 0] - direct_st[:n_ov, 0]
                d_r = reap_st[sh : sh + n_ov, 1] - direct_st[:n_ov, 1]
                ref_e = np.sum(direct_st[:n_ov] ** 2)
            best_snr = float(10.0 * np.log10((ref_e + 1e-18) / (np.sum(d_l ** 2) + np.sum(d_r ** 2) + 1e-18)))
            best_max = float(max(np.max(np.abs(d_l)), np.max(np.abs(d_r))))
            best_lag = int(lag)
            assert best_snr > 110.0, f"REAPER CLAP vs direct CLAP parity failed: SNR={best_snr:.2f} dB (lag={best_lag})"

            # 6b. Extract exact VST3 UID from REAPER's scan cache & run REAPER VST3 smoke render
            m_uid = re.search(r"PhaseMatch\.vst3=[^,]+,([^,]+),", vst_ini)
            vst3_id = m_uid.group(1) if m_uid else ""
            assert vst3_id, f"Could not parse PhaseMatch.vst3 UID from:\n{vst_ini}"
            batch_vst3 = td / "batch_vst3.txt"
            batch_vst3.write_text(
                f"""{az_wav}
<CONFIG
  OUTPATH "{out_dir}"
  OUTPATTERN "reaper_vst3_az"
  SRATE 48000
  NCH 2
  USEFX 1
  <FXCHAIN
    BYPASS 0 0 0
    <VST "VST3: Phase Match (Lumonopolis)" PhaseMatch.vst3 0 "" {vst3_id} ""
    >
    WAK 0 0
  >
  <OUTFMT
    ZXZhdxgAAQ==
  >
>
"""
            )
            subprocess.run(
                [str(REAPER_BIN), "-newinst", "-nosplash", "-ignoreerrors", "-cfgfile", str(ini_dst), "-batchconvert", str(batch_vst3)],
                env=env,
                timeout=30,
                capture_output=True,
                text=True,
                check=True,
            )
            reap_vst3, _ = load_wav(out_dir / "reaper_vst3_az.wav", mono=False)
            assert reap_vst3.shape[0] > 0 and np.all(np.isfinite(reap_vst3))

            results["reaper"] = {
                "clap_indexed": True,
                "vst3_indexed": True,
                "vst3_uid": vst3_id,
                "clap_render_sr": sr_rc,
                "clap_render_samples": int(reap_st.shape[0]),
                "clap_pdc_lag_samples": best_lag,
                "clap_vs_direct_snr_db": round(best_snr, 2),
                "clap_vs_direct_max_err": float(f"{best_max:.3e}"),
                "azimuth_hf_before_db": m_before["hf_sum_gain_db"],
                "azimuth_hf_reaper_clap_db": m_reaper["hf_sum_gain_db"],
                "vst3_reaper_smoke_ok": True,
            }

    if "--save" in sys.argv:
        out_p = Path(sys.argv[sys.argv.index("--save") + 1])
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
