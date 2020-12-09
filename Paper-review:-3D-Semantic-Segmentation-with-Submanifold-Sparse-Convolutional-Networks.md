# Paper

* **Title**: 3D Semantic Segmentation with Submanifold Sparse Convolutional Networks
* **Authors**: Benjamin Graham, Martin Engelcke, Laurens van der Maaten
* **Link**: https://arxiv.org/abs/1711.10275
* **Tags**: 3D, Convolutional network, Optimization
* **Year**: 2017

# Summary

* What
  * The paper describes a method to optimize the processing of sparse data with convolutional neural networks.
  * Dramatically reduces computational load -> speeds up processing on sparse data.
  * 'Sparse': Data of lower 'effective' dimensionality than its representation form: line on 2d image, points in 3d, etc.
  * Examples:
    * Let ....
    * Improve ...

* How
  * They use the additional (d + 1) dimension for d-dimensional data to track with it the "active" path throughout hidden layers to the output.
  * They assume that ...
  * They feed the content image through the VGG net and extract the ...
  * How to calculate/Implement a *WHATEVER FEATURE NAME*:
    * Take the ....
  * Now you have the content representation (activations of a layer) and the style representation (Gram Matrices).
  * Create a new image of the size of the content image. Fill it with random white noise.
  * Feed that image through VGG to get its content representation and style representation. (This step will be repeated many times during the image creation.)
* Results



![Examples](images/A_Neural_Algorithm_for_Artistic_Style__examples.jpg?raw=true "Examples")

*One example input image with different styles added to it.*

-------------------------

# Rough chapter-wise notes

* Page 1
  * ...

* Page 2
  * ...
