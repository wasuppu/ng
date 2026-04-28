package ng

import (
	"fmt"
	"math"
	"strings"
)

type NDArray struct {
	data    []float64
	shape   []int
	strides []int
	offset  int
	size    int
}

func New(data []float64, shape ...int) *NDArray {
	validateShape(shape)
	size := prodInts(shape)
	if len(data) != size {
		panic(fmt.Sprintf("data length %d does not match shape %v (size=%d)", len(data), shape, size))
	}

	buf := make([]float64, len(data))
	copy(buf, data)
	return &NDArray{
		data:    buf,
		shape:   cloneInts(shape),
		strides: stridesFromShape(shape),
		offset:  0,
		size:    size,
	}
}

func Scalar(v float64) *NDArray {
	return &NDArray{
		data:    []float64{v},
		shape:   []int{},
		strides: []int{},
		offset:  0,
		size:    1,
	}
}

func Vector(data []float64) *NDArray {
	return New(data, len(data))
}

func Matrix(rows [][]float64) *NDArray {
	if len(rows) == 0 {
		return New([]float64{}, 0, 0)
	}

	cols := len(rows[0])
	flat := make([]float64, 0, len(rows)*cols)
	for _, row := range rows {
		if len(row) != cols {
			panic("all matrix rows must have the same length")
		}
		flat = append(flat, row...)
	}
	return New(flat, len(rows), cols)
}

func Zeros(shape ...int) *NDArray {
	validateShape(shape)
	return &NDArray{
		data:    make([]float64, prodInts(shape)),
		shape:   cloneInts(shape),
		strides: stridesFromShape(shape),
		offset:  0,
		size:    prodInts(shape),
	}
}

func Ones(shape ...int) *NDArray {
	a := Zeros(shape...)
	for i := range a.data {
		a.data[i] = 1
	}
	return a
}

func Full(v float64, shape ...int) *NDArray {
	a := Zeros(shape...)
	for i := range a.data {
		a.data[i] = v
	}
	return a
}

func Arange(start, stop, step float64) *NDArray {
	if step == 0 {
		panic("step cannot be zero")
	}

	var data []float64
	if step > 0 {
		for x := start; x < stop; x += step {
			data = append(data, x)
		}
	} else {
		for x := start; x > stop; x += step {
			data = append(data, x)
		}
	}
	return Vector(data)
}

func (a *NDArray) Shape() []int {
	return cloneInts(a.shape)
}

func (a *NDArray) Strides() []int {
	return cloneInts(a.strides)
}

func (a *NDArray) Dim() int {
	return len(a.shape)
}

func (a *NDArray) Size() int {
	return a.size
}

func (a *NDArray) IsScalar() bool {
	return len(a.shape) == 0
}

func (a *NDArray) IsContiguous() bool {
	return slicesEqual(a.strides, stridesFromShape(a.shape))
}

func (a *NDArray) Clone() *NDArray {
	return New(a.Flat(), a.shape...)
}

func (a *NDArray) Contiguous() *NDArray {
	if a.IsContiguous() && a.offset == 0 {
		return a.Clone()
	}
	return New(a.Flat(), a.shape...)
}

func (a *NDArray) Flat() []float64 {
	out := make([]float64, a.size)
	if a.size == 0 {
		return out
	}

	index := make([]int, len(a.shape))
	for ordinal := 0; ordinal < a.size; ordinal++ {
		toIndex(ordinal, a.shape, index)
		out[ordinal] = a.valueAt(index)
	}
	return out
}

func (a *NDArray) At(index ...int) float64 {
	return a.data[a.position(index)]
}

func (a *NDArray) Set(v float64, index ...int) {
	a.data[a.position(index)] = v
}

func (a *NDArray) Reshape(shape ...int) *NDArray {
	validateShape(shape)
	if prodInts(shape) != a.size {
		panic(fmt.Sprintf("cannot reshape %v into %v", a.shape, shape))
	}
	if !a.IsContiguous() {
		panic("reshape currently requires contiguous array; call Contiguous() first")
	}

	return &NDArray{
		data:    a.data,
		shape:   cloneInts(shape),
		strides: stridesFromShape(shape),
		offset:  a.offset,
		size:    a.size,
	}
}

func (a *NDArray) Transpose(axes ...int) *NDArray {
	if len(axes) == 0 {
		axes = make([]int, a.Dim())
		for i := range axes {
			axes[i] = a.Dim() - 1 - i
		}
	}
	if len(axes) != a.Dim() {
		panic("transpose axes length must match dimension count")
	}
	checkPermutation(axes, a.Dim())

	shape := make([]int, len(axes))
	strides := make([]int, len(axes))
	for i, axis := range axes {
		shape[i] = a.shape[axis]
		strides[i] = a.strides[axis]
	}

	return &NDArray{
		data:    a.data,
		shape:   shape,
		strides: strides,
		offset:  a.offset,
		size:    a.size,
	}
}

func (a *NDArray) BroadcastTo(shape ...int) *NDArray {
	viewShape, viewStrides := broadcastView(a.shape, a.strides, shape)
	return &NDArray{
		data:    a.data,
		shape:   viewShape,
		strides: viewStrides,
		offset:  a.offset,
		size:    prodInts(shape),
	}
}

func (a *NDArray) Add(b *NDArray) *NDArray {
	return binaryOp(a, b, func(x, y float64) float64 { return x + y })
}

func (a *NDArray) Sub(b *NDArray) *NDArray {
	return binaryOp(a, b, func(x, y float64) float64 { return x - y })
}

func (a *NDArray) Mul(b *NDArray) *NDArray {
	return binaryOp(a, b, func(x, y float64) float64 { return x * y })
}

func (a *NDArray) Div(b *NDArray) *NDArray {
	return binaryOp(a, b, func(x, y float64) float64 { return x / y })
}

func (a *NDArray) AddScalar(v float64) *NDArray {
	return a.Add(Scalar(v))
}

func (a *NDArray) MulScalar(v float64) *NDArray {
	return a.Mul(Scalar(v))
}

func (a *NDArray) Neg() *NDArray {
	return a.Map(func(x float64) float64 { return -x })
}

func (a *NDArray) Exp() *NDArray {
	return a.Map(math.Exp)
}

func (a *NDArray) Log() *NDArray {
	return a.Map(math.Log)
}

func (a *NDArray) Map(fn func(float64) float64) *NDArray {
	out := Zeros(a.shape...)
	if a.size == 0 {
		return out
	}

	index := make([]int, len(a.shape))
	for ordinal := 0; ordinal < a.size; ordinal++ {
		toIndex(ordinal, a.shape, index)
		out.data[ordinal] = fn(a.valueAt(index))
	}
	return out
}

func (a *NDArray) SumAll() float64 {
	total := 0.0
	for _, v := range a.Flat() {
		total += v
	}
	return total
}

func (a *NDArray) Sum(keepDims bool, axes ...int) *NDArray {
	normalized := normalizeAxes(axes, a.Dim())
	if len(normalized) == 0 {
		return Scalar(a.SumAll())
	}

	reduceAxis := make([]bool, a.Dim())
	for _, axis := range normalized {
		reduceAxis[axis] = true
	}

	outShape := make([]int, 0, a.Dim())
	for axis, size := range a.shape {
		if reduceAxis[axis] {
			if keepDims {
				outShape = append(outShape, 1)
			}
			continue
		}
		outShape = append(outShape, size)
	}

	if len(outShape) == 0 {
		outShape = []int{}
	}

	out := Zeros(outShape...)
	if a.size == 0 {
		return out
	}

	inIndex := make([]int, a.Dim())
	outIndex := make([]int, len(outShape))

	for ordinal := 0; ordinal < a.size; ordinal++ {
		toIndex(ordinal, a.shape, inIndex)
		projectReducedIndex(inIndex, reduceAxis, keepDims, outIndex)
		pos := out.offset + indexToPosition(outIndex, out.strides)
		out.data[pos] += a.valueAt(inIndex)
	}

	return out
}

func (a *NDArray) MatMul(b *NDArray) *NDArray {
	if a.Dim() != 2 || b.Dim() != 2 {
		panic("matmul currently supports only 2D arrays")
	}
	if a.shape[1] != b.shape[0] {
		panic(fmt.Sprintf("matmul shape mismatch: %v and %v", a.shape, b.shape))
	}

	m, k, n := a.shape[0], a.shape[1], b.shape[1]
	out := Zeros(m, n)
	for i := range m {
		for j := range n {
			sum := 0.0
			for t := range k {
				sum += a.At(i, t) * b.At(t, j)
			}
			out.Set(sum, i, j)
		}
	}
	return out
}

func (a *NDArray) String() string {
	return fmt.Sprintf("NDArray(shape=%v, strides=%v, data=%s)", a.shape, a.strides, formatNested(a))
}

func shapeBroadcast(shapeA, shapeB []int) []int {
	maxDim := max(len(shapeA), len(shapeB))
	out := make([]int, maxDim)

	for i := range maxDim {
		a := dimFromRight(shapeA, i)
		b := dimFromRight(shapeB, i)

		switch {
		case a == 1:
			out[maxDim-1-i] = b
		case b == 1:
			out[maxDim-1-i] = a
		case a == b:
			out[maxDim-1-i] = a
		default:
			panic(fmt.Sprintf("shapes %v and %v are not broadcastable", shapeA, shapeB))
		}
	}

	return out
}

func binaryOp(a, b *NDArray, fn func(float64, float64) float64) *NDArray {
	outShape := shapeBroadcast(a.shape, b.shape)
	left := a.BroadcastTo(outShape...)
	right := b.BroadcastTo(outShape...)
	out := Zeros(outShape...)
	if out.size == 0 {
		return out
	}

	index := make([]int, len(outShape))
	for ordinal := 0; ordinal < out.size; ordinal++ {
		toIndex(ordinal, outShape, index)
		out.data[ordinal] = fn(left.valueAt(index), right.valueAt(index))
	}
	return out
}

func (a *NDArray) valueAt(index []int) float64 {
	return a.data[a.offset+indexToPosition(index, a.strides)]
}

func (a *NDArray) position(index []int) int {
	if len(index) != len(a.shape) {
		panic(fmt.Sprintf("index %v has %d dims, want %d", index, len(index), len(a.shape)))
	}
	for axis, v := range index {
		if v < 0 || v >= a.shape[axis] {
			panic(fmt.Sprintf("index %v out of bounds for shape %v", index, a.shape))
		}
	}
	return a.offset + indexToPosition(index, a.strides)
}

func indexToPosition(index []int, strides []int) int {
	pos := 0
	for axis, v := range index {
		pos += v * strides[axis]
	}
	return pos
}

func toIndex(ordinal int, shape []int, out []int) {
	if len(shape) == 0 {
		return
	}
	for axis := len(shape) - 1; axis >= 0; axis-- {
		out[axis] = ordinal % shape[axis]
		ordinal /= shape[axis]
	}
}

func stridesFromShape(shape []int) []int {
	strides := make([]int, len(shape))
	step := 1
	for axis := len(shape) - 1; axis >= 0; axis-- {
		strides[axis] = step
		step *= shape[axis]
	}
	return strides
}

func broadcastView(shape, strides, target []int) ([]int, []int) {
	if !slicesEqual(shapeBroadcast(shape, target), target) {
		panic(fmt.Sprintf("cannot broadcast shape %v to %v", shape, target))
	}

	outStrides := make([]int, len(target))
	shift := len(target) - len(shape)
	for axis := len(target) - 1; axis >= 0; axis-- {
		srcAxis := axis - shift
		if srcAxis < 0 {
			outStrides[axis] = 0
			continue
		}
		if shape[srcAxis] == target[axis] {
			outStrides[axis] = strides[srcAxis]
			continue
		}
		if shape[srcAxis] == 1 && target[axis] >= 1 {
			outStrides[axis] = 0
			continue
		}
		panic(fmt.Sprintf("cannot broadcast shape %v to %v", shape, target))
	}

	return cloneInts(target), outStrides
}

func projectReducedIndex(inIndex []int, reduceAxis []bool, keepDims bool, outIndex []int) {
	outPos := 0
	for axis, v := range inIndex {
		if reduceAxis[axis] {
			if keepDims {
				outIndex[outPos] = 0
				outPos++
			}
			continue
		}
		outIndex[outPos] = v
		outPos++
	}
}

func normalizeAxes(axes []int, dims int) []int {
	if len(axes) == 0 {
		out := make([]int, dims)
		for i := range out {
			out[i] = i
		}
		return out
	}

	seen := make(map[int]bool, len(axes))
	out := make([]int, 0, len(axes))
	for _, axis := range axes {
		if axis < 0 {
			axis += dims
		}
		if axis < 0 || axis >= dims {
			panic(fmt.Sprintf("axis %d out of range for %d dims", axis, dims))
		}
		if seen[axis] {
			panic(fmt.Sprintf("duplicate axis %d", axis))
		}
		seen[axis] = true
		out = append(out, axis)
	}
	return out
}

func validateShape(shape []int) {
	for _, size := range shape {
		if size < 0 {
			panic(fmt.Sprintf("shape cannot contain negative size: %v", shape))
		}
	}
}

func checkPermutation(axes []int, dims int) {
	seen := make([]bool, dims)
	for _, axis := range axes {
		if axis < 0 || axis >= dims || seen[axis] {
			panic(fmt.Sprintf("invalid permutation %v for %d dims", axes, dims))
		}
		seen[axis] = true
	}
}

func prodInts(shape []int) int {
	total := 1
	for _, size := range shape {
		total *= size
	}
	return total
}

func cloneInts(xs []int) []int {
	out := make([]int, len(xs))
	copy(out, xs)
	return out
}

func slicesEqual(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func dimFromRight(shape []int, offset int) int {
	index := len(shape) - 1 - offset
	if index < 0 {
		return 1
	}
	return shape[index]
}

func formatNested(a *NDArray) string {
	if a.Dim() == 0 {
		return fmt.Sprintf("%g", a.At())
	}
	index := make([]int, a.Dim())
	return formatNestedAt(a, 0, index)
}

func formatNestedAt(a *NDArray, axis int, index []int) string {
	if axis == a.Dim() {
		return fmt.Sprintf("%g", a.valueAt(index))
	}

	parts := make([]string, a.shape[axis])
	for i := 0; i < a.shape[axis]; i++ {
		index[axis] = i
		parts[i] = formatNestedAt(a, axis+1, index)
	}
	return "[" + strings.Join(parts, ", ") + "]"
}
