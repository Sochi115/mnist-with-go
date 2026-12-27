package main

import (
	"encoding/gob"
	"errors"
	"fmt"
	"math"
	"os"

	"gonum.org/v1/gonum/mat"
)

type savedNetwork struct {
	Layers []savedLayer
}

type savedLayer struct {
	Weights [][]float64
	Biases  []float64
}

// Export saves trained layer weights and biases in Gob format.
func (nn *neuralNet) Export(path string) error {
	if nn == nil || len(nn.hiddenLayers) == 0 || nn.outputLayer == nil {
		return errors.New("network is not trained")
	}

	layers := append(append([]*layer(nil), nn.hiddenLayers...), nn.outputLayer)
	saved := savedNetwork{Layers: make([]savedLayer, len(layers))}
	for i, current := range layers {
		if current == nil || current.weights == nil || current.biases == nil {
			return fmt.Errorf("layer %d is incomplete", i)
		}
		rows, cols := current.weights.Dims()
		biasRows, biasCols := current.biases.Dims()
		if rows == 0 || cols == 0 || biasRows != 1 || biasCols != cols {
			return fmt.Errorf("layer %d has invalid weight or bias dimensions", i)
		}

		savedLayer := savedLayer{
			Weights: make([][]float64, rows),
			Biases:  mat.Row(nil, 0, current.biases),
		}
		for row := range rows {
			savedLayer.Weights[row] = mat.Row(nil, row, current.weights)
		}
		saved.Layers[i] = savedLayer
	}

	file, err := os.Create(path)
	if err != nil {
		return err
	}
	defer file.Close()
	return gob.NewEncoder(file).Encode(saved)
}

// LoadNetwork restores an inference-ready network from a Gob file.
func LoadNetwork(path string) (*neuralNet, error) {
	file, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var saved savedNetwork
	if err := gob.NewDecoder(file).Decode(&saved); err != nil {
		return nil, fmt.Errorf("decode network: %w", err)
	}
	if len(saved.Layers) < 2 {
		return nil, errors.New("network must contain at least one hidden layer and one output layer")
	}

	layers := make([]*layer, len(saved.Layers))
	inputNeurons := 0
	previousNeurons := 0
	for i, current := range saved.Layers {
		rows := len(current.Weights)
		if rows == 0 || len(current.Weights[0]) == 0 {
			return nil, fmt.Errorf("layer %d has empty weights", i)
		}
		cols := len(current.Weights[0])
		if len(current.Biases) != cols {
			return nil, fmt.Errorf("layer %d has %d biases; want %d", i, len(current.Biases), cols)
		}
		if i > 0 && rows != previousNeurons {
			return nil, fmt.Errorf("layer %d has %d inputs; previous layer has %d outputs", i, rows, previousNeurons)
		}

		weights := make([]float64, 0, rows*cols)
		for row, values := range current.Weights {
			if len(values) != cols {
				return nil, fmt.Errorf("layer %d row %d has %d weights; want %d", i, row, len(values), cols)
			}
			for _, value := range values {
				if math.IsNaN(value) || math.IsInf(value, 0) {
					return nil, fmt.Errorf("layer %d contains a non-finite weight", i)
				}
				weights = append(weights, value)
			}
		}
		for _, value := range current.Biases {
			if math.IsNaN(value) || math.IsInf(value, 0) {
				return nil, fmt.Errorf("layer %d contains a non-finite bias", i)
			}
		}

		layers[i] = &layer{
			weights: mat.NewDense(rows, cols, weights),
			biases:  mat.NewDense(1, cols, current.Biases),
		}
		if i == 0 {
			inputNeurons = rows
		}
		previousNeurons = cols
	}

	nn := &neuralNet{
		config: neuralNetConfig{
			inputNeurons:  inputNeurons,
			outputNeurons: previousNeurons,
		},
		hiddenLayers: layers[:len(layers)-1],
		outputLayer:  layers[len(layers)-1],
	}
	for _, current := range nn.hiddenLayers {
		rows, cols := current.weights.Dims()
		nn.config.hiddenLayerConfigs = append(nn.config.hiddenLayerConfigs, layerConfig{
			inputNeurons: rows,
			neurons:      cols,
		})
	}
	return nn, nil
}
