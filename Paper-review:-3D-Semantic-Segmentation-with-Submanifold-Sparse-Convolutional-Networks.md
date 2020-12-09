# Paper

* **Title**: 3D Semantic Segmentation with Submanifold Sparse Convolutional Networks
* **Authors**: Benjamin Graham, Martin Engelcke, Laurens van der Maaten
* **Link**: https://arxiv.org/abs/1711.10275
* **Tags**: 3D, Convolutional network, Optimization
* **Year**: 2017

# Summary

* What
  * The paper describes an approach to optimize the processing of sparse data with convolutional neural networks.
  * Dramatically reduces computational load -> speeds up processing on sparse data.
  * 'Sparse': Data of lower 'effective' dimensionality than its representation form: line on 2d image, points in 3d, etc.
  * Proposed _submanifold sparse convolutional networks_ (**SSCNs**) for the efficient processing of high-dimensional, sparse input data.
  * They explain naming "SSCNs" because network process _low-dimensional_ data living in a space of _higher dimensionality_

* Aimed problems
  * Conv nets are expensive tools for data in higher dimensionalities
     * If the most space in an input signal is empty, processing of the remaining part could be optimized to use resources only for useful information processing
  * Dilation of the sparse activation via convolutions:
     * Conv networks are inherently not suited for the processing of sparse data because of their inherent properties.
     * Widening of the receptive field with consecutive ordinary convolution applied is a harmful property for segmentation tasks.
     * Together with wider receptive field sparsity of data decreases, and activations are dilated in deeper layers.
        * Illustration: Sparse inputs after applied 3x3 convolution smear its activations in usual Conv nets:                 
![ConvNet activation dilation ptoblem](https://github.com/facebookresearch/SparseConvNet/blob/master/img/i.gif)
         * To limit the dilation of sparsity with convolution they _restrict_ the output of each Conv layer only to **active at input** points:
![Active regions](https://github.com/facebookresearch/SparseConvNet/blob/master/img/img.gif)
     * To preserve spacial information from the neighboring pixels (passes) passing forward the **pooling or strided convolutions layers** are _essential_

      * _following illustration and description are taken from_ ([_author's git repo_](https://github.com/facebookresearch/SparseConvNet)):
      * ![layers gif](https://github.com/facebookresearch/SparseConvNet/blob/master/img/img_stridedConv_conv_deconv.gif)
    ![layers view range subscript](https://github.com/facebookresearch/SparseConvNet/blob/master/img/img_stridedConv_conv_deconv.png)
    + (i) an active point is highlighted; a convolution with stride 2 sees the green active sites
    + (ii) and produces output
    + (iii) 'children' of a highlighted active point from (i) are highlighted;
    + a submanifold sparse convolution sees the green active sites (iv) and produces output (v);
    + a deconvolution operation sees the green active sites (vi) and produces output (vii).

* How
  * They use the additional _(d + 1)st_ dimension for _d_-dimensional data to track the **"active"** path throughout hidden layers to the output.
  * Sparse "active" route is precomputed in advance on each iteration, then active "mask" will be applied for all required computations.
  * Active "route" is tracked by the hash table, where the pixel (or weight in hidden layer) position is a key and ...?
  * Also the "activity" features could be used to sparsify originally non-sparse data, using some threshold to remove some weak data points. 
  * To mark the "inactive" elements of a network they used the **ground state** of a feature vector: all zeros, some value at the **ground state** position.
    * The _Value _of a **ground state** (_**ground value**_) is similar to bias coming from the dataset itself.
    * Therefore the _**ground value**_ calculated _once_ **per** forward **pass **at _training_ time, and only _once_ **for all** forward passes at _test_ time.

### Operators
* Sparse convolution operator (_old_):
  * Defined as **SC**(_m, n, f, s_) with _m_ input feature planes, _n_ output feature planes, a filter size of _f_, and stride _s_
  * Defines active region based on its receptive field of size _f^d_.
  * Example: For the input of size _l_, then the output has size _(l−f+s)/s_
  * Reduces approx ~50% of computations.

* Submanifold Sparse convolution operator (_new_):
  * **SSC**(_m, n, f_) is a modification of **SC**(_m, n, f, s=1_)
  * Input is padded with _(f −1)/2_ zeros such that _input size == output size_
  * Output is active **iff** the _central pixel of the receptive field_ is active (no activity dilation)
  * They assume that ...
  * They feed the content image through the VGG net and extract the ...

* Activation function (_old/same_)
  * Ordinary but _applied **only** to active sites_

* Pooling
  * Max-pooling **MP**(_f, s_) and average-pooling **AP**(_f, s_) are variant of **SC**(_·, ·, f, s_).
  * **MP** takes the _max_(zero vector, input feature vectors in the receptive field)
  * **AP** calculates _f−d_ times the _sum of the active input vectors_.

* Deconvolution
  * **DC**(_·, ·, f, s_) is an inverse of the **SC**(_·, ·, f, s_)
  * Active output regions are the same as the active inputs of **SC**

### Implementation

* State of  **(S)SC** layer stored as **matrix** and **hash-table**
  * **Matrix** has size **_a × m_** and contains one row for each of the _**a**_ _active sites_
  * **Hash-table**:  contains (_**location, row**_) pairs for all _active sites_
     * _**location**_ is a tuple of integer coordinates
     * _**row**_: indicates _row _in the _feature matrix_
* Prerequisites:
  * Given a convolution filter size _`f`_
  * Let _`F = {0, 1, . . . , f−1}^d`_ denote the spatial size of the convolutional filter
  * Define **`rule_book`**: a collection _`R = (Ri: i ∈ F)`_ of _`f^d`_ integer matrices each with two columns
* SC(m, n, f, s):
  1. * On single iteration: **Input hash-table** combined with points in the **input layers** and all the points in the **output layer** that _can see them_  =>  **output hash table** and **rule book**.
     * When an **output site** is _first _visited, a _new entry_ is created in the output **hash table**.
     * For each active input _`x`_ located at point _`i`_ in the _receptive field_ of an output **_`y`_**, add a row **`(inputhash(x), output-hash(y))`** to rule book element _**`Ri`**_
  2. * Initialize the _output matrix_ to all _zeros_
     * For each _`i ∈ F`_, there is a parameter matrix _`Wi ∈ R^(m×n)`_
     * For each row _`(j, k)`_ in _`Ri`_ multiply the _`j`_-th row of the _input feature matrix_ by _`Wi`_ and add it to the _`k`_-th row of the
_output feature matrix_ (could be done in _GPU_)
* SSC:
  1. 2. _are the same_ as for **SC**
  * Notes:
      * _input hash table_ is re-used for the _output_ (construct an appropriate `rule_book`)
      * As the sparsity pattern does not change, the same `rule_book` can be re-used in the network until a _pooling_ or _subsampling _layer is encountered.

* Cost estimate notes:
   * For _`a`_ active points in the input layer, the cost of building the input hash-table is _`O(a)`_.
   * For **FCN** and **U-Net** hash-tables and rule-books is also _`O(a)`_ regardless of the depth of the network, as each downsampling reduces the number of activations _multiplicatively_
   * **SC** costs approx as the _voting algorithm_, while **SSC **has a _lower_ cost, as there is _no interaction_ between the active points.

### Experiments
* Architecture examples:
  * ![sample architectures](https://github.com/KushnirDmytro/ucuCV2020_HW5/blob/main/3D_SemSegm_SSCN/img/sample_architectures.gif)
* Performance results:
  * ![performance results](https://github.com/KushnirDmytro/ucuCV2020_HW5/blob/main/3D_SemSegm_SSCN/img/SSCN%20performance%20comparison.gif)
     * Comparison with baseline methods:
       * [ShapeContext](https://ieeexplore.ieee.org/document/993558)
       * Dense 3D ConvNet is a dense version of the **SSCN**
       * [Multi view 2D convolutional network](https://www.cv-foundation.org/openaccess/content_iccv_2015/papers/Su_Multi-View_Convolutional_Neural_ICCV_2015_paper.pdf)

     * Comparison between architectures:
        * **C3**: operates on single spatial resolution by stacking **SSC**(·, ·, 3) convolutions. Used `8,16,32 or 64` filters/layer, and `2, 4, or 6` layers.
        * **FCNs** & **U-net**:  `8, 16, 32, or 64` filters in the first layer, x2 filters per downsampling. `Conv_blocks` stacks of `1, 2, or`
`3 **SSC**` or stacks of `1, 2, or 3 resid_block`

-------------------------

### Usable code:
Their [software toolbox for constructing **SSCNs**](https://github.com/facebookresearch/SparseConvNet) is publicly available.