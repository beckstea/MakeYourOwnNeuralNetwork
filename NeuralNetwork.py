import numpy
import scipy.special
import matplotlib.pyplot
%matplotlib inline

class NeuralNetwork:

    def __init__(self, inputNodeCount, hiddenNodeCount, outputNodeCount, learningRate):
        self.inputNodeCount = inputNodeCount
        self.hiddenNodeCount = hiddenNodeCount
        self.outputNodeCount = outputNodeCount
        self.learningRate = learningRate

        self.weightsInputHidden = numpy.random.normal(0.0, pow(self.inputNodeCount, -0.5), (self.hiddenNodeCount, self.inputNodeCount))
        self.weightsHiddenOutput = numpy.random.normal(0.0, pow(self.hiddenNodeCount, -0.5), (self.outputNodeCount, self.hiddenNodeCount))

        self.activationFunction = lambda x: scipy.special.expit(x)

        self.debugVerbose = False
        
        self.printInit()
        
    def train(self, inputsList, targetsList):
        inputsArray = numpy.array(inputsList, ndmin=2).T
        targetsArray = numpy.array(targetsList, ndmin=2).T

        hiddenInputs = numpy.dot(self.weightsInputHidden, inputsArray)
        hiddenOutputs = self.activationFunction(hiddenInputs)

        finalInputs = numpy.dot(self.weightsHiddenOutput, hiddenOutputs)
        finalOutputs = self.activationFunction(finalInputs)

        outputErrors = targetsArray - finalOutputs
        hiddenErrors = numpy.dot(self.weightsHiddenOutput.T, outputErrors)

        # update the weights between the hidden layer and the output layer
        self.weightsHiddenOutput += self.learningRate * numpy.dot((outputErrors * finalOutputs * (1 - finalOutputs)), numpy.transpose(hiddenOutputs))

        # update the weights betweeen the input and the hidden layer
        self.weightsInputHidden += self.learningRate * numpy.dot((hiddenErrors * hiddenOutputs * (1 - hiddenOutputs)), numpy.transpose(inputsArray))

    def debugPrint(self, title, array):
        if(self.debugVerbose):
            print()
            print(title)
            print(array)
            

    def query(self, inputsList):

        self.debugPrint('inputsList', inputsList)

        inputsArray = numpy.array(inputsList, ndmin=2).T
   
        self.debugPrint('inputsArray', inputsArray)

        self.debugPrint('weightsInputHidden',self.weightsInputHidden)
        hiddenInputs = numpy.dot(self.weightsInputHidden, inputsArray)
        self.debugPrint('hiddenInputs', hiddenInputs)

        hiddenOutputs = self.activationFunction(hiddenInputs)
        self.debugPrint('hiddenOutputs', hiddenOutputs)


        self.debugPrint('weightsHiddenOutput',self.weightsHiddenOutput)
        finalInputs = numpy.dot(self.weightsHiddenOutput, hiddenOutputs)
        self.debugPrint('finalInputs', finalInputs)

        finalOutputs = self.activationFunction(finalInputs)
        self.debugPrint('finalOutputs', finalOutputs)

    
        self.debugPrint('finalOutputs', finalOutputs)
        
        return finalOutputs

    def printInit(self):
        if(self.debugVerbose):
            print('inputNodeCount: ' + str(self.inputNodeCount))
            print('hiddenNodeCount: ' + str(self.hiddenNodeCount))
            print('outputNodeCount: ' + str(self.outputNodeCount))
            print('learningRate: ' + str(self.learningRate))

inputNodes = 784
hiddenNodes = 200
outputNodes = 10
learningRate = 0.1
epochs = 5

neuralNetwork = NeuralNetwork(inputNodes, hiddenNodes, outputNodes, learningRate)

# import training data
trainingFile = open("/home/kevin/Desktop/mnist_dataset/mnist_train.csv","r")
trainingList = trainingFile.readlines()
trainingFile.close()

# train the neural network
for epoch in range(epochs):
    for record in trainingList:
        trainingValues = record.split(",")
        
        # don't need to reshape after conversion to float since we aren't graphing
        trainingValuesFloat = numpy.asarray(trainingValues[1:], dtype=float)
    
        # scale to sigma function friendly range
        scaledTrainingValues = (trainingValuesFloat / 255 * 0.99) + 0.01
    
        # ten outputs
        targets = numpy.zeros(outputNodes) + 0.01
        # first value in the record is the target label
        targets[int(trainingValues[0])] = 0.99
    
        neuralNetwork.train(scaledTrainingValues, targets)

# import testing data
testFile = open("/home/kevin/Desktop/mnist_dataset/mnist_test.csv","r")
testList = testFile.readlines()
testFile.close()

# test the neural network with a single query
# testValues = testList[0].split(',')
# testArray = numpy.asarray(testValues[1:], dtype=float)
# testImageArray = testArray.reshape((28,28))
# scaledTestArray = (testArray / 255 * 0.99) + 0.01
# print(testValues[0])
# matplotlib.pyplot.imshow(testImageArray, cmap="Greys", interpolation='None')
# print(neuralNetwork.query(scaledTestArray))

# test the neural network with the entire test data set

scoreCard = []

for testRecord in testList:
    testValues = testRecord.split(',')
    correctLabel = int(testValues[0])
    # print(correctLabel, "correct label")
    testArray = numpy.asarray(testValues[1:], dtype=float)
    scaledTestArray = (testArray / 255 * 0.99) + 0.01
    outputs = neuralNetwork.query(scaledTestArray)
    networkLabel = numpy.argmax(outputs)
    # print(networkLabel, "network label")

    if( correctLabel == networkLabel):
        scoreCard.append(1)
    else:
        scoreCard.append(0)
    
# print(scoreCard)
scoreCardArray = numpy.asarray(scoreCard)
averageCorrect = scoreCardArray.sum() / len(scoreCardArray)
print("performance = ", averageCorrect)



