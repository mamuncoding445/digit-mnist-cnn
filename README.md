This is my first individual project, a two branch CNN for MNIST digit classification.

After recently finishing my introductory machine learning course at university. I am looking to actually build something to gain more hands-on experience in the world of machine learning. I know most people usually start with a house-prediction model but that seemed boring, so I decided to learn how to make a handwriting digit recognition model. While maybe not conventional, I recorded everything I learnt in a journel which can be found under notebooks/notes.txt. For learning the relevant concepts in this project, I used StatQuest, deeplizard and Claude. 

This model uses the MNIST dataset which stores images of the digits (0-9) (as matrices) and outputs which digit (0-9) it 'reads' the image to be. We use a convolutional neural network. The model's architecture is
adapted from a notebook (`digit-mnist.ipynb`) by Vinay Uniyal([@Vinay10100](https://github.com/Vinay10100))

Notebooks contains the raw code that I wrote when first learning how to build the model, includes manual functions such as softmax and cross_entropy as I believed making these functions manually first would further my understanding of how they work. 

We also included a validation set, as the original project only splits the data into training and test, but the test data was used in deciding when to stop training so it is an optimistic estimate to the model's performance on new data. 

A diagram was also included of the model's architecture for clarity for both myself and the user.

Results
We found the model to have a test accuracy of 98.44%, taking 11 Epochs to train on. The most common mistakes the model would make are mistaking 7's for 9's and 2's for 7's.
