"""An external sensor-only policy and an independent post-episode evaluator."""

from davinci_rcm.env import Action, JawAction, MultiArmCutEnv
from davinci_rcm.safety import TruthReadInControl, control_context


def policy(obs, step, names):
    # Deliberately test the interlock on the first request.
    if step == 0:
        return Action("ecm", (99., 0., .08))
    q = dict(zip(names, obs.joint_positions, strict=True))
    for arm in ("psm1", "psm3"):
        if q[arm + "_joint10"] > 0:
            return JawAction(arm, 0.)
    return JawAction("psm2", .5)


def main():
    with MultiArmCutEnv(backend="offline", max_steps=4) as env:
        obs, info = env.reset(seed=42)
        print(f"RGB {obs.rgb.shape} | encoders {len(env.encoder_names)}")
        with control_context():
            while True:
                action = policy(obs, info["step"], env.encoder_names)
                obs, reward, terminated, truncated, info = env.step(action)
                print(f"{info['step']} {action.arm}: {info['safety_code']} reward={reward:.1f}")
                if terminated or truncated:
                    break
            try:
                env.score_episode()
            except TruthReadInControl:
                print("TruthReadInControl: scoring blocked inside policy")
        print(f"terminated={terminated} truncated={truncated}")
        print(env.score_episode())


if __name__ == "__main__":
    main()
