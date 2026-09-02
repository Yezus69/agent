"""AGENT — a coach, a body, and a gym.

The body is a small recurrent pixel policy trained by PPO in a gym of
emulator instances with savestates. The coach is a local LLM/VLM that
watches, explores, defines practices as code, reads the learning curves,
and composes skills. See docs/ARCHITECTURE.md.
"""
