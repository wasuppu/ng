package main

import (
	"fmt"

	"github.com/wasuppu/ng"
)

func main() {
	a := ng.Matrix([][]float64{{1, 2}, {3, 4}})
	b := ng.Vector([]float64{1, 2})
	fmt.Println(a.Add(b))
}
