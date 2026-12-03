After completing my Introduction to Machine Learning Course at ANU, 
I am interested in actually building things using what I've learnt + more
This will be my first proper project and will hopefully result in a functioning 
image classification model using convolutional neural networks. I will be writing notes on what I am learning while completing this project.

Day 1 
Topics covered 
- Basics of TensorFlow, importing the data 

Day 2 
Topics covered 
- Proprocessing of the data, converting the image from a (28,28) tensor to a (28,28,1) tensor to account for the channel an image must have to work with convolutional layers. Used tf.expand.dims((img, -1)) to do this
- Using operations tf.cast to change the data type of the tensor from a tensor of uint8 to a tensor of floats (needed when training as we will multiply them by possibly fractional weights)
- Normalising values of our tensor to be between 0 and 1 
- Seperating our dataset into 50,000 training, 10,000 validation, 10,000 testing (this is different from the original project)
- Training utilises a form of gradient descnet, (Adam). We first create image,label pairs, then we preprocess those pairs. Then we keep those results in memory. Then we randomise the order (using shuffle) so that our batches are random. Then we group consequetive elements into batches. Then we prepare the next batch while the model trains on the current one 
- Learnt the importance of the order, why cache comes before map, why shuffle comes before batch, etc

Day 3 
Topics covered
- Didn't get much done but made my own convolution function to really understand how the convolution layer works. Inputs a kernel and a image and outputs the feature map. 

Day 4
Topics covered
- Understanding the motivation behind ReLU. The function itself isnt important, its lack of linearity is. We want a non linear function between each layer A, B as we know without this. A(Bx) = ABx (layers can be reduced down). Max pooling is what reduces the dimensionality of the feature map and is more tolerant of small shifts in which a feature appears, relies on correlation between similar cells.
- We find that looping takes too much time so we reshape our feature map from (H,W) to (H/2, 2, W/2, 2) essentially turning our matrix into a block matrix. Maximising over axis 1,3 returns us our maxpool 
- We first proprocessed our data by making the values between 0 and 1 as this makes it easier to train our model. This only applies to the input, but as we apply weights to it, we find that the value may suddenly grow large between layers which can again slow down training. Motivating the need for batch normalisation which happens on a batch specific level. 
- Dropout is a layer in a neural network (only present in training) that takes in an input and with probability p maps it to 0 and with probability 1- p it multiplies it by 1/p 

Day 5 
Topics Covered 
 - Learnt about softmax and cross-entropy in more depth. For softmax calculations, we find that if our logits (scores prior to exponentiation) are too big, then np.exp(.) overflows so our solution is to subtract the maximum value from every entry, and this does not change the value of softmax. I got to learn more about usage of numpy, as we used many operations such np.max(axis=1, keepdims=True) which is very helpful for changing things about certain rows 
 - Cross entropy was relatively straight forward, learnt that probs[np.arange(n), labels] helps picks out the relevant probabilities which we use for calculated cross-entropy
- Revised the entire structure of the model, starting from the input which is given to two branches. Branch A first applies Conv2D with 32 filters, then again (this time with 32 channels), then maxpooling which reduces dimensions to (12,12,32), then batch normalisation which reduces size. Branch B also outputs (12,12,32) so concentateing the branches gives an output of (12,12,64). 
- This is the start of when we observe a regular neural network in place. The input is then passed from Dense 32 which essentially combines all the features and passes them through a layer that outputs 32 outputs per pass, only applying it to the last axis outputting (12,12,32). Then we flatten this down into a singular vector of size (4608, ), that vector is then passed through Dense 256 (the most complicated layer of our model) which gives us a vector of (256, ), again passed from ReLU activation function .Then to reduce overfitting, we pass it to the Dropout 0.5 function that makes half our values 0 and doubles the other half. Then finally we pass it through Dense 10 which gives us our 10 logits for each digit, where softmax can finally calculate their probabilities and our model selects the one with the highest probability.
- After going through each step of the model, the training itself turns out to be quite simple thanks to the keras package. We also learnt that the model will train on at most 100 epochs, but if we find that the validation loss stops decreasing for 4 epoches in a row, then we stop early. This is to prevent overfitting 