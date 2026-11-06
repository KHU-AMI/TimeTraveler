<div align="center">

# TimeTraveler

### Temporal Strategy Planning with Time Dictionary for Streaming Video Understanding

[Minkuk Kim](https://www.linkedin.com/in/minkuk-kim/)<sup>1</sup>, [Junho Kim](https://jhkim0911.github.io/)<sup>2†</sup>, [Seong Tae Kim](https://www.linkedin.com/in/seong-tae-kim-b2b04086/)<sup>1†</sup>

<sup>1</sup>Kyung Hee University &nbsp;&nbsp; <sup>2</sup>University of Illinois Urbana-Champaign &nbsp;&nbsp; <sup>†</sup>Corresponding authors

[![NeurIPS 2026](https://img.shields.io/badge/NeurIPS-2026-68448B)](https://neurips.cc/Conferences/2026)
[![Project Page](https://img.shields.io/badge/Project-Page-A40F16)](https://geppa.github.io/TimeTraveler/)
[![arXiv](https://img.shields.io/badge/arXiv-coming%20soon-lightgrey)](#)

</div>

<p align="center">
  <img src="https://geppa.github.io/TimeTraveler/static/images/teaser.jpg" width="90%" alt="TimeTraveler overview">
</p>

## News

- **[2026.09]** TimeTraveler is accepted to NeurIPS 2026.
- **[Coming soon]** Code release. Star or watch this repository to get notified.

## Overview

TimeTraveler is a training-free framework for streaming video question answering.

While the video plays, a small captioner writes every second into a **Time Dictionary**, a set of structured, timestamped captions that keep details such as on-screen text, object attributes, and spatial layout. When a question arrives, the **Temporal Strategy Planner** decides where the evidence is: in the past, in the current scene, or in the future. TimeTraveler then looks back through the dictionary, reads the current caption, or waits until the event happens, and a frozen MLLM answers once.

Without any training, TimeTraveler improves Qwen3-VL-8B from 51.70 to 58.02 on OVO-Bench and from 59.33 to 64.51 on StreamingBench.

## Release Plan

- [ ] Time Dictionary construction (captioning and embedding)
- [ ] Temporal Strategy Planner and the three evidence branches
- [ ] Evaluation on OVO-Bench and StreamingBench

## Citation

The BibTeX entry will be added once the NeurIPS 2026 proceedings are published.

## Contact

For questions, please open an issue.
