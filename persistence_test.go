package main

import (
	"encoding/gob"
	"math"
	"os"
	"path/filepath"
	"testing"

	"gonum.org/v1/gonum/mat"
)

func TestExportLoadNetworkPreservesPredictions(t *testing.T) {
	nn := &neuralNet{
		hiddenLayers: []*layer{{
			weights: mat.NewDense(2, 3, []float64{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}),
			biases:  mat.NewDense(1, 3, []float64{0.01, 0.02, 0.03}),
		}},
		outputLayer: &layer{
			weights: mat.NewDense(3, 2, []float64{0.7, 0.8, 0.9, 1.0, 1.1, 1.2}),
			biases:  mat.NewDense(1, 2, []float64{0.04, 0.05}),
		},
	}
	input := mat.NewDense(2, 2, []float64{1, 2, 3, 4})
	want, err := nn.predict(input)
	if err != nil {
		t.Fatal(err)
	}

	path := filepath.Join(t.TempDir(), "model.gob")
	if err := nn.Export(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := LoadNetwork(path)
	if err != nil {
		t.Fatal(err)
	}
	got, err := loaded.predict(input)
	if err != nil {
		t.Fatal(err)
	}

	rows, cols := want.Dims()
	if gotRows, gotCols := got.Dims(); gotRows != rows || gotCols != cols {
		t.Fatalf("loaded prediction shape = %dx%d; want %dx%d", gotRows, gotCols, rows, cols)
	}
	for row := range rows {
		for col := range cols {
			if math.Abs(got.At(row, col)-want.At(row, col)) > 1e-12 {
				t.Errorf("prediction[%d,%d] = %g; want %g", row, col, got.At(row, col), want.At(row, col))
			}
		}
	}

	if loaded.config.inputNeurons != 2 || loaded.config.outputNeurons != 2 || len(loaded.config.hiddenLayerConfigs) != 1 {
		t.Fatalf("loaded architecture config = %+v; want input=2, output=2, one hidden layer", loaded.config)
	}
}

func TestLoadNetworkRejectsInvalidLayerShapes(t *testing.T) {
	path := filepath.Join(t.TempDir(), "invalid.gob")
	file, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	invalid := savedNetwork{Layers: []savedLayer{
		{Weights: [][]float64{{1, 2}}, Biases: []float64{0, 0}},
		{Weights: [][]float64{{1}}, Biases: []float64{0}}, // input count mismatches previous output count
	}}
	if err := gob.NewEncoder(file).Encode(invalid); err != nil {
		t.Fatal(err)
	}
	if err := file.Close(); err != nil {
		t.Fatal(err)
	}

	if _, err := LoadNetwork(path); err == nil {
		t.Fatal("LoadNetwork accepted disconnected layers")
	}
}
