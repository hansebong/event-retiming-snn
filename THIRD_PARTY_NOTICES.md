# Third-party sources

The supplied research tree includes extensions of earlier implementations. Original notices and source text are retained.

- `spikeAttack/README.md` identifies **ssharmin/spikingNN-adversarial-attack**, code associated with *Inherent Adversarial Robustness of Deep Spiking Neural Networks: Effects of Discrete Input Encoding and Non-Linear Activations* (ECCV 2020): https://github.com/ssharmin/spikingNN-adversarial-attack
- The supplied PLIF model family corresponds to *Incorporating Learnable Membrane Time Constant to Enhance Learning of Spiking Neural Networks* (ICCV 2021): https://github.com/fangwei123456/Parametric-Leaky-Integrate-and-Fire-Spiking-Neuron
- Runtime libraries include PyTorch, torchvision, SpikingJelly, tonic, NumPy, pandas, matplotlib, and h5py. These remain governed by their respective licenses.
- The static-image loader refers to an external `hybrid-snn-conversion/self_models` implementation. The separate source tree and original checkpoint provenance are required for that execution path.

The collected source bundle contains no LICENSE file. GitHub repository metadata for the two upstream repositories above reported no detected license on the packaging date, 2026-12-10. This release therefore declares no blanket MIT/Apache license for the collected tree. Original copyright and usage terms remain with their respective rights holders. Dataset and checkpoint rights are separate from this source index.
