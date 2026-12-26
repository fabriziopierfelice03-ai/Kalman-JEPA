import json

def dump_pusht():
    d = json.load(open("results/dino_wm_pusht_proprio_v2_3seed.json"))
    print("=== PUSHT v2 3-SEED ===")
    for r in ["clean", "partial_occlusion", "camera_blackout", "ood_snow_0.85", "ood_glitch_decoy"]:
        print(f"-- {r}")
        for m in d["model_names"]:
            x = d["summary"][m]["regimes"][r]
            ex = (
                f" | K:{x['K_vis']:.3f}->{x['K_occ']:.3f}(rec={x['K_recovery']:.3f})"
                f" LP={x['patch_auroc_rsens']:.4f} Fr={x['frame_auroc_r']:.3f} TrP={x['frame_auroc_trp']:.3f}"
                if r != "clean" else ""
            )
            print(
                f"  {m:18s}: Succ={x['success_rate_mean']:4.1f}+-{x['success_rate_std']:4.1f}%"
                f" c75={x['cov75_rate_mean']:4.1f}% MC={x['max_cov_mean']:.3f}+-{x['max_cov_std']:.3f}"
                f" LM={x['clean_latent_mse_mean']:.3f}{ex}"
            )

def dump_aloha(fname, tag):
    d = json.load(open("results/" + fname))
    print(f"\n=== {tag} ({fname}) | LAT={d.get('latency')} ===")
    for r in d["regimes"]:
        print(f"-- {r}")
        for m in d["model_names"]:
            x = d["summary"][m]["regimes"][r]
            ex = (
                f" | K:{x['K_vis_mean']:.3f}->{x['K_occ_mean']:.3f}(rec={x['K_recovery_mean']:.3f})"
                f" LP={x['patch_auroc_rsens_mean']:.4f} Fr={x['frame_auroc_r_mean']:.3f}"
                f" TrP={x.get('frame_auroc_trp_mean', 0):.3f}"
                if r != "clean" else ""
            )
            print(
                f"  {m:18s}: LM={x['clean_latent_mse_mean']:.3f}"
                f" R2={x['probe_r2_mean']:.3f}+-{x['probe_r2_std']:.3f}"
                f" RMSE={x['probe_rmse_rad_mean']:.3f}"
                f" BC={x['bc_action_mse_mean']:.3f}+-{x['bc_action_mse_std']:.3f}{ex}"
            )

dump_pusht()
dump_aloha("real_video_aloha_v2_3seed.json", "ALOHA cam_high DINOv2-S")
dump_aloha("real_video_aloha_wrist_3seed.json", "ALOHA cam_left_wrist DINOv2-S")
dump_aloha("real_video_aloha_siglip_3seed.json", "ALOHA cam_high SigLIP-B/16")
dump_aloha("real_video_aloha_dinov2b_3seed.json", "ALOHA cam_high DINOv2-B/14")
