# Image Captioning using BLIP

This project demonstrates how to fine-tune the **Salesforce BLIP (Bootstrapping Language-Image Pre-training)** model for image captioning using the **Flickr30k** dataset. The goal is to generate descriptive captions for images.

## Project Overview

Image captioning is a multimodal task that involves generating a textual description for a given image. This project leverages the pre-trained `Salesforce/blip-image-captioning-base` model and fine-tunes it on the Flickr30k dataset to improve its performance on specific captioning tasks.

## Dataset

The project uses the **Flickr30k** dataset, which consists of 31,783 images collected from Flickr, together with 5 reference sentences provided by human annotators for each image.

*   **Images:** Located in `flickr30k_images/`
*   **Captions:** Located in `captions.txt`

## Prerequisites

To run this project, you need the following libraries installed:

*   `transformers`
*   `datasets`
*   `evaluate`
*   `rouge_score`
*   `accelerate`
*   `torch`
*   `pandas`
*   `Pillow`
*   `scikit-learn`
*   `matplotlib`

You can install the necessary dependencies using pip:

```bash
pip install transformers datasets evaluate rouge_score accelerate torch pandas pillow scikit-learn matplotlib
```

## Project Structure

*   `notebook/image-captionning-using-blip.ipynb`: The main Jupyter Notebook containing the code for data preparation, training, evaluation, and visualization.
*   `Blip finetunned model/`: Directory containing the fine-tuned model artifacts (config, model weights, tokenizer, etc.).

## Usage

1.  **Environment Setup:** Install the required libraries.
2.  **Data Preparation:** Load and preprocess the Flickr30k dataset.
3.  **Model Configuration:** Initialize the BLIP model and processor.
4.  **Training:** Fine-tune the model using the `Trainer` API. The notebook includes a robust training loop with memory management.
    > **Note:** Training this model on the full Flickr30k dataset took approximately **8 hours** using **dual T4 GPUs**.
5.  **Evaluation:** Evaluate the model using qualitative (visual inspection) and quantitative (BLEU, ROUGE scores) metrics.
6.  **Inference:** Generate captions for new images using the fine-tuned model.

## Results

The notebook provides:
*   **Qualitative Results:** Side-by-side comparison of generated captions vs. ground truth captions.
*   **Quantitative Results:** BLEU and ROUGE scores to measure the quality of the generated captions.
*   **Visualization:** A grid of images with their generated captions.

## Acknowledgments

*   **Model:** [Salesforce BLIP](https://huggingface.co/Salesforce/blip-image-captioning-base)
*   **Dataset:** [Flickr30k](https://www.kaggle.com/datasets/hsankesara/flickr-image-dataset)
