# Visual Turing Test: Simulating the World

Agents write code that recreates what a camera recorded. Results, figures and videos: https://wenhaochai.com/exps/visual-turing-test.html

- [`robotic/`](robotic/): the agent gets three real videos of a robot scene and writes a physical simulator, which must predict other real videos of the same scene. Tasks, data, score and the simulators that agents wrote.
- [`image/`](image/) and [`video/`](video/): the agent renders an everyday photograph or a clip of 5 seconds, and a judge decides whether it passes for real. Rules, prompts, the real photographs and clips. The code, renders and traces of all 144 runs: https://huggingface.co/datasets/wchai/visual-turing-test

## Licence

The code, the prompts and the simulators in this repository are under the [MIT licence](LICENSE). The recordings, photographs and clips, and pictures cut from them, keep the licences of their sources: [`NOTICE`](NOTICE), [`image/README.md`](image/README.md) and [`video/README.md`](video/README.md).
