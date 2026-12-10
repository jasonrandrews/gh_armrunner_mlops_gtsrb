# MLOps GTSRB Project

This is an example project to run ML Ops workflows on Arm using GitHub Actions.

## Running workflows on Arm

The workflows use the standard Linux Arm64 runner label `ubuntu-24.04-arm` and a versioned Arm PyTorch image. See the [GitHub-hosted runner reference](https://docs.github.com/en/actions/reference/runners/github-hosted-runners) for availability and limits.

1. Run **Train Model** and copy its run ID from the URL.
2. Run **Test Model** with that run ID. The workflow reports accuracy and profiles the same batch with oneDNN enabled and disabled. Download the `inference-report` artifact to keep the results.
3. Add `DOCKER_USERNAME` and `DOCKER_PASSWORD` (a Docker Hub access token) as repository secrets. Run **Deploy to Docker Hub** with the training run ID to publish the trained model.
4. To run the three stages together, start **Train, Test and Deploy Model**. The stages share the trained model through a workflow artifact.

For the walkthrough, see [Optimize MLOps with Arm-hosted GitHub Runners](https://learn.arm.com/learning-paths/servers-and-cloud-computing/gh-runners/).

## Machine Learning Operations (MLOps)
With machine learning use-cases evolving and scaling, comes an increased need for reliable workflows to maintain them. There are many regular tasks that can be automated in the ML lifecycle. Models need to be re-trained, while ensuring they still perform at their best capacity. New training data needs to be properly stored and pre-processed, and the models need to be deployed in a good production environment. Developer Operations (DevOps) refers to good practices for CI/CD. The domain-specific needs for ML, combined with state of the art DevOps knowledge, created the term MLOps.

## German Traffic Sign Recognition Benchmark (GTSRB)
In this Learning path, you will train and test a PyTorch model for use in Traffic Sign recognition. You will use the GTSRB dataset to train the model. The dataset is free to use under the [Creative Commons](https://creativecommons.org/publicdomain/zero/1.0/) license. It contains thousands of images of traffic signs found in Germany. Thanks to the availability and real-world connection, it has become a well-known resource to showcase ML applications. Additionally, given that it is a benchmark, you can apply it in a MLOps context to compare model improvements. This makes it a great candidate for this Learning Path, where you compare the performance of your trained model using oneDNN enabled and disabled.
