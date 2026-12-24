package main

import (
	"encoding/csv"
	"fmt"
	"log"
	"os"
	"strconv"
	"time"

	"gonum.org/v1/gonum/floats"
	"gonum.org/v1/gonum/mat"
)

func main() {
	fmt.Println("Parsing train data...")

	inputs, labels := makeInputsAndLabelsMnist("data/mnist_train.csv")

	_, inputCols := inputs.Dims()
	_, labelCols := labels.Dims()

	config := neuralNetConfig{
		inputNeurons:       inputCols,
		outputNeurons:      labelCols,
		numEpochs:          500,
		learningRate:       0.1,
		hiddenLayerConfigs: []layerConfig{{inputCols, 32}, {32, 16}},
	}

	fmt.Println("Training...")
	// Training
	network := newNetwork(config)

	start := time.Now()
	if err := network.train(inputs, labels); err != nil {
		log.Fatal(err)
	}

	elapsed := time.Since(start)
	fmt.Printf("Training took %s\n", elapsed)

	fmt.Println("Parsing test data...")
	// Parse test data
	testInputs, testLabels := makeInputsAndLabelsMnist("data/mnist_test.csv")

	fmt.Println("Predicting...")
	// Make predictions
	predictions, err := network.predict(testInputs)
	if err != nil {
		log.Fatal(err)
	}

	// Calculate accuracy
	var truePosNeg int
	numPreds, _ := predictions.Dims()
	for i := range numPreds {
		actualClass := floats.MaxIdx(mat.Row(nil, i, testLabels))
		predictedClass := floats.MaxIdx(mat.Row(nil, i, predictions))
		if predictedClass == actualClass {
			truePosNeg++
		}
	}

	accuracy := float64(truePosNeg) / float64(numPreds)

	fmt.Printf("\nAccuracy = %0.2f\n\n", accuracy)
}

func makeInputsAndLabelsIris(filename string) (*mat.Dense, *mat.Dense) {
	f, err := os.Open(filename)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	reader := csv.NewReader(f)
	reader.FieldsPerRecord = 7

	rawCSVData, err := reader.ReadAll()
	if err != nil {
		log.Fatal(err)
	}

	numSamples := len(rawCSVData) - 1
	inputsData := make([]float64, 4*numSamples)
	labelsData := make([]float64, 3*numSamples)

	var inputsIndex int
	var labelsIndex int

	for idx, record := range rawCSVData {
		// skip header
		if idx == 0 {
			continue
		}

		// Loop over each value in a row
		for i, val := range record {

			parsedVal, err := strconv.ParseFloat(val, 64)
			if err != nil {
				log.Fatal(err)
			}

			if i == 4 || i == 5 || i == 6 {
				labelsData[labelsIndex] = parsedVal
				labelsIndex++
				continue
			}

			inputsData[inputsIndex] = parsedVal
			inputsIndex++
		}
	}

	inputs := mat.NewDense(numSamples, 4, inputsData)
	labels := mat.NewDense(numSamples, 3, labelsData)
	return inputs, labels
}

func makeInputsAndLabelsMnist(filename string) (*mat.Dense, *mat.Dense) {
	f, err := os.Open(filename)
	if err != nil {
		log.Fatal(err)
	}
	defer f.Close()

	reader := csv.NewReader(f)
	reader.FieldsPerRecord = 785

	rawCSVData, err := reader.ReadAll()
	if err != nil {
		log.Fatal(err)
	}

	numSamples := len(rawCSVData) - 1
	inputsData := make([]float64, 784*numSamples)
	labelsData := make([]float64, 10*numSamples)

	var inputsIndex int
	var labelsIndex int

	for idx, record := range rawCSVData {
		// skip header
		if idx == 0 {
			continue
		}

		// Loop over each value in a row
		for i, val := range record {

			if i == 0 {
				parsedVal, err := strconv.ParseInt(val, 10, 64)
				if err != nil {
					log.Fatal(err)
				}

				labelsData[labelsIndex*10+int(parsedVal)] = 1.0
				labelsIndex++
				continue
			}

			parsedVal, err := strconv.ParseFloat(val, 64)
			if err != nil {
				log.Fatal(err)
			}

			inputsData[inputsIndex] = parsedVal / 255
			inputsIndex++
		}
	}

	inputs := mat.NewDense(numSamples, 784, inputsData)
	labels := mat.NewDense(numSamples, 10, labelsData)
	return inputs, labels
}
