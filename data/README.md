# Oxford · feature release

This is a processed subset of the [Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/~vgg/data/pets/) by Omkar M. Parkhi, Andrea Vedaldi, Andrew Zisserman and C. V. Jawahar. See [Cats and Dogs](https://www.robots.ox.ac.uk/~vgg/publications/2012/Parkhi12/), CVPR 2012.

We selected 200 samples from each of four breeds (Abyssinian, Bengal, Birman, Bombay) and converted them into aligned numerical views. This release contains derived features, reference labels, cached image–text similarities and selected row indices. It omits the source photos.

| File | Contents |
| --- | --- |
| [oxford_4n_x.mat](oxford_4n_x.mat) | Three aligned matrices X1 (800 × 1764), X2 (800 × 10), X3 (800 × 128) and Y (1 × 800) for evaluation |
| [clip_scores.npz](clip_scores.npz) | 800 × 4 cosine similarities, the four prompt strings and the frozen CLIP model digest |
| [anchors.npz](anchors.npz) | Reference Top-10 row IDs per prompt, scores and provenance |
| [SHA256SUMS](SHA256SUMS) | Checksums for the three inputs |

For every row, the program applies softmax over the four prompt similarities from [OpenAI CLIP](https://github.com/openai/CLIP) ViT-B/32. It ranks all 800 rows separately for each prompt and checks the top ten against the saved zero-based IDs. Keep the original row order. The text template in the cache is `a photo of a {breed}, a type of pet.`

## Data license

The Oxford-IIIT Pet Dataset and these adapted data files are distributed under [Creative Commons Attribution-ShareAlike 4.0 International](https://creativecommons.org/licenses/by-sa/4.0/). Copyright in the original images remains with their respective owners. Please credit the source authors, link the license, indicate changes and share adaptations under the same license. This notice covers the data in this directory.
