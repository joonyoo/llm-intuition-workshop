# An Intuitive Understanding of LLMs

A workshop that builds an intuitive picture of how large language models work, from text going in to text coming out, with just enough linear algebra to make the key ideas concrete.

## Who this is for

People who use LLMs and want to know what is going on inside them. You don't need a background in machine learning. If you remember vectors and matrix multiplication from school (or are willing to relearn them in about 20 minutes), you have everything you need.

## What you'll learn

- **Tokens:** how text is broken into pieces a model can work with
- **Embeddings:** how each token becomes a vector, and why "meaning as direction" works
- **Light linear algebra:** vectors, dot products, cosine similarity, and matrix multiplication as a transformation of space
- **Attention:** how a token decides which other tokens matter, explained with dot products
- **The transformer block:** attention plus feed-forward layers, stacked
- **Next-token prediction:** logits, softmax, temperature, and sampling
- **Training vs. inference:** what the model learns, and what happens when you send a prompt

## Workshop format

Each section pairs a short conceptual explanation with a visual or hands-on example. The math is kept small enough to work through by hand (2D and 3D vectors) before scaling up to real model dimensions.

## Repository layout

```
.
├── README.md
├── LICENSE                 # CC BY 4.0, for the pages, slides, GIFs and text
├── LICENSE-CODE            # MIT, for the scripts and the notebook
├── encoder_explainer.html  # "Where Words Live": how a transformer gives each word a vector
├── hidden_dimensions.html  # "Hidden Dimensions": the dot product as a similarity meter
├── cnn_letter_b.html       # "Seeing the Letter B": interactive CNN explainer
├── backprop_digits.html    # "How a Network Learns": cost, gradient descent and backprop on MNIST, trains live
├── one_neuron.html         # "One Neuron by Hand": the arithmetic of one activation on a 6×6 digit
├── qkv_attention.html      # "Query, Key, Value": self-attention end to end on "The river bank was muddy"
├── transformer_steps.html  # "From Text to Next Token": a whole transformer forward pass, step by step
├── Encoding.ipynb          # Word-vector arithmetic with GloVe embeddings (gensim)
├── slides/
│   └── LLM_Foundations.pdf # Workshop slide deck
├── assets/gifs/            # Black-and-white GIFs of each CNN step, for slides
├── model/                  # Weights of the tiny letter CNN that cnn_letter_b.html runs live
├── data/                   # MNIST subset embedded in backprop_digits.html
└── tools/                  # Scripts: train the CNN, build the MNIST subset, embed both, render the GIFs
```

Open any page directly in a browser. None needs a server or build step.

## Status

In development.

## Further reading

1. **[Transformer Explainer](https://poloclub.github.io/transformer-explainer/)** (Georgia Tech Polo Club): how transformers process text and predict the next token, step by step.
2. **[LLM Visualization](https://bbycroft.net/llm)** (Brendan Bycroft): a 3D look inside the layers and components of an LLM.
3. **[3Blue1Brown: Neural networks](https://www.3blue1brown.com/?topic=neural-networks)**: animated lessons on neural networks, transformers and the math behind them.
4. **[The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/)** (Jay Alammar): still the clearest explanation of Q, K and V.
5. **[TensorFlow Playground](https://playground.tensorflow.org/)**: a tiny neural network you can train and break in your browser.
6. **[A Visual Guide to Attention Variants](https://magazine.sebastianraschka.com/p/visual-attention-variants)** (Sebastian Raschka): a visual comparison of the main attention methods used in LLMs.
7. **[A Visual Guide to Mixture of Experts](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mixture-of-experts)** (Maarten Grootendorst): routers, experts and load balancing, all in diagrams.
8. **[LLM Inference Handbook](https://handbook.modular.com/llm-inference-basics/what-is-llm-inference/)** (Modular): everything that happens between your prompt and the first token.
9. **[Neuronpedia](https://www.neuronpedia.org/)**: an interactive look at what the features inside AI models represent.
10. **[Embedding Atlas](https://apple.github.io/embedding-atlas/)** (Apple): a visual map of embedding clusters, similarities and relationships.

## License

- **Workshop content** (the HTML pages, slides, GIFs and text) is licensed under [Creative Commons Attribution 4.0 International](LICENSE) (CC BY 4.0). You may share and adapt it, including commercially, as long as you give credit.
- **Code** (the scripts in `tools/` and the notebook) is licensed under the [MIT License](LICENSE-CODE).
- **MNIST data** is not covered by either. `data/mnist_subset.json` and the copy embedded in `backprop_digits.html` are derived from the MNIST database (Yann LeCun, Corinna Cortes and Christopher J.C. Burges) and remain under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
