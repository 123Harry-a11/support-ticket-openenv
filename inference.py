"""
inference.py — Simple random agent that interacts with AncientFutureEnv API.
Scaler hackathon checker requires this file at repo root.
"""

import random
import requests

BASE_URL = "http://localhost:8000"


def run_episode(base_url: str = BASE_URL, max_steps: int = 200, verbose: bool = True):
    # Reset environment
    resp = requests.post(f"{base_url}/reset", json={"seed": 42})
    resp.raise_for_status()
    data = resp.json()

    session_id = data["session_id"]
    total_reward = 0.0

    if verbose:
        print(f"Episode started. Session: {session_id}")

    for step in range(max_steps):
        action = random.randint(0, 6)
        resp = requests.post(
            f"{base_url}/step",
            json={"session_id": session_id, "action": action},
        )
        if resp.status_code == 404:
            if verbose:
                print("Session ended early.")
            break
        resp.raise_for_status()
        result = resp.json()

        total_reward += result["reward"]

        if verbose and step % 20 == 0:
            info = result["info"]
            print(
                f"  Step {info['step']:3d} | action={action} | "
                f"reward={result['reward']:+.3f} | era={info['era']} | "
                f"pop={info['population']}"
            )

        if result["terminated"]:
            if verbose:
                print(f"Episode terminated at step {result['info']['step']}")
            break

    if verbose:
        print(f"Total reward: {total_reward:.4f}")

    return total_reward


if __name__ == "__main__":
    run_episode()
