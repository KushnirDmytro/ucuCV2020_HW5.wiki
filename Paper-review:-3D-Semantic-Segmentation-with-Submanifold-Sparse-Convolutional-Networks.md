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
  * Widening of the receptive field with consecutive ordinary convolution applied is a harmful property for segmentation tasks.
  * Together with wider receptive field sparsity of data decreases, and activations are dilated in deeper layers.
    * ![](https://github.com/facebookresearch/SparseConvNet/blob/master/img/i.gif)

    * Sparse inputs after applied 3x3 convolution smear its activations in usual Conv nets
    

* How
  * They use the additional _(d + 1)_ dimension for _d_-dimensional data to track with it the "active" path throughout hidden layers to the output.
  * They assume that ...
  * They feed the content image through the VGG net and extract the ...

  * Preserving the sparsity and suppressing activation dilation will also destroy the context of data, so it requires additional mechanics to track:
  * 

  * _following illustration and description are taken from_ ([_author's git repo_](https://github.com/facebookresearch/SparseConvNet)):
  * ![layers gif](https://github.com/facebookresearch/SparseConvNet/blob/master/img/img_stridedConv_conv_deconv.gif)
    ![layers view range subscript](https://github.com/facebookresearch/SparseConvNet/blob/master/img/img_stridedConv_conv_deconv.png)
    + (i) an active point is highlighted; a convolution with stride 2 sees the green active sites
    + (ii) and produces output
    + (iii) 'children' of a highlighted active point from (i) are highlighted;
    + a submanifold sparse convolution sees the green active sites (iv) and produces output (v);
    + a deconvolution operation sees the green active sites (vi) and produces output (vii).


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
