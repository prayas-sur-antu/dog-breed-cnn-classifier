# Dog Breed Image Classification (CNN, TensorFlow)

A convolutional neural network built from scratch in TensorFlow/Keras to classify images of five dog breeds: beagle, Bernese mountain dog, doberman, labrador retriever, and Siberian husky.

This started as a Dataquest portfolio project. I worked through it to understand the full image-classification pipeline — loading image data, building CNNs, controlling overfitting, and evaluating predictions.

## What it does

- Loads images from folders using `image_dataset_from_directory`, with an 80/20 train–validation split, resized to 256×256 and batched.
- Trains three progressively better models and compares them.
- Evaluates the final model by comparing predicted vs. actual breed on the validation set, alongside the images themselves.

## Approach and results

The interesting part of this project is watching overfitting appear and then get controlled. All accuracies are on the validation set; random guessing on five classes is 20%.

| Model | Training accuracy | Validation accuracy | Note |
|-------|------------------|--------------------|------|
| Basic CNN (single conv layer) | ~99% | ~29% | Severe overfitting — memorises the training set |
| Deeper CNN (3 conv blocks + max-pooling + dropout) | ~64% | ~33% | Gap narrows, but still overfitting |
| Deeper CNN + data augmentation (flip/rotate/zoom) | ~56% | ~44% | Augmentation closes the gap and improves generalisation |

The takeaway is not the final number but the trajectory: a model that scores 99% on training and 29% on validation has learned nothing useful, and augmentation is what actually improves performance on unseen images. On a small dataset like this, ~44% on five breeds from a from-scratch CNN is a realistic result, and transfer learning would be the natural next step to push it higher.

## Tech stack

Python, TensorFlow / Keras, Pillow, pandas, NumPy.

## Dataset link 
https://drive.google.com/uc?export=download&id=1sj62C-9WKD09-8iYSeEvXmAGQoY2oFFQ

## Notes

- Data augmentation (random flip, rotation, zoom) is applied only during training.
- The confusion between visually similar breeds is visible in the prediction table at the end of the notebook.
- A clear next step would be transfer learning from a pretrained network (e.g., MobileNet or ResNet) instead of training a small CNN from scratch.
