We want to build a dataset preprocessing pipeline for wmt25 japanese -> chinese data. 
We have the raw training parts data in another directory so the directory should be settable via an environment variable.
We are going to want to run this on the slurm cluster and potentially test locally if possible.
We do not want to interfere with the current egs/launch.sh script. This work should live in its own directory. It may need its own conda environment as well.

We want the data preprocessing pipeline to allow for multiple steps to be inserted independently and there should be some kind of tracking to know which steps have been completed. 
It should also be rerunnable and resumable in case things crash. When running via slurm we should be able to split it across multiple compute nodes to speed up the processing.

At a minimum we want the following pre-processing modules:
* data de-duplication
* language id
* quality estimation (CometKiwi, XComet, Laser)

This is currently for bitext datasets.

We are also going to want to sample the dataset to try to generate higher quality subsets. We should be able to sort by various quality metrics and then sample.
