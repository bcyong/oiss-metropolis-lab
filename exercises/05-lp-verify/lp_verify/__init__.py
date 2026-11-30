"""Exercise 5: loss prevention verification.

Cheap rules flag suspicious moments, a vision language model (VLM) hosted by NVIDIA checks
each one, and only the ones it backs become OISS Incidents, each with a face-blurred clip as
Evidence, for a person to review. This mirrors the alerts flow in NVIDIA's Video Search and
Summarization (VSS) blueprint, where computer vision triggers a VLM check.

    cd exercises/05-lp-verify
    uv run python -m lp_verify poselift      # score the pose rule on PoseLift
    uv run python -m lp_verify verify        # Intel and RetailAction clips -> VLM -> OISS
    uv run python -m lp_verify inspect       # what data, models and keys were found

See exercises/05-lp-verify/README.md.
"""
