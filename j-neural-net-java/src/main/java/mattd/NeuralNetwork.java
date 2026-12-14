package mattd;

import com.google.common.base.Function;
import com.google.common.collect.Maps;
import org.apache.commons.lang3.tuple.MutablePair;
import org.apache.commons.lang3.tuple.Pair;
import org.jspecify.annotations.NonNull;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.util.*;
import java.util.function.Supplier;
import java.util.stream.Collectors;
import java.util.stream.IntStream;


public class NeuralNetwork {

    public static final int MINIMUM_LAYER_SIZE = 2;
    public static final Logger LOGGER = LoggerFactory.getLogger(NeuralNetwork.class);
    public static final int FIRST_WEIGHTED_LAYER_NUMBER = 2;
    private final Map<Integer, List<Neuron>> layeredNeurons;

    public NeuralNetwork(List<Integer> layerSizes){
        this(layerSizes, Neuron.NeuronBuilder.DEFAULT_ACTIVATION_FUNCTION);
    }

    public NeuralNetwork(List<Integer> layerSizes, Neuron.ActivationFunction activationFunction) {
        vetoNotEnoughLayers(layerSizes);
        layeredNeurons = new HashMap<>();
        // initial ("input") neurons
        layeredNeurons.put(1, createNeurons(
                getDesiredSizeOfLayer(1, layerSizes), () -> Neuron.NeuronBuilder.createInputNeuronWithValue(0.0)));

        for (int layerNumber = 2; layerNumber <= layerSizes.size(); layerNumber++) {
            int prevLayer = layerNumber - 1;
            layeredNeurons.put(layerNumber, createNeurons(
                    getDesiredSizeOfLayer(layerNumber, layerSizes),
                    () -> Neuron.NeuronBuilder.createNeuronWithInputsUsingActivationFunction(layeredNeurons.get(prevLayer).stream().map(
                                    (Function<Neuron, Pair<Neuron, Double>>)
                                            previousLeyerNeuron -> new MutablePair<>(previousLeyerNeuron, Math.random() - 0.5))
                            .collect(Collectors.toList()), 0.0, activationFunction)));
        }
    }

    @SafeVarargs
    public NeuralNetwork(List<Neuron>... neurons){
        vetoBadArgument(neurons);
        layeredNeurons = new HashMap<>();
        int i = 1;
        for (List<Neuron> neuron : neurons) {
            layeredNeurons.put(i++, neuron);
        }
    }

    private static void vetoBadArgument(List<Neuron>[] neurons) {
        if (neurons == null || neurons.length < MINIMUM_LAYER_SIZE){
            throw new RuntimeException("Layer sizes must be greater than 1 (and non null)");
        }
    }

    private Integer getDesiredSizeOfLayer(int layerNo, List<Integer> layerSizes) {
        return layerSizes.get(layerNo - 1); // size of layer is a list - it's index is @-1
    }

    private List<Neuron> createNeurons(Integer neuronCount, Supplier<Neuron> neuronCreator) {
        return IntStream.range(0, neuronCount)
                .mapToObj(nodeNUmber -> neuronCreator.get())
                .collect(Collectors.toList());
    }

    /**
     * @return Returns weights of layers. Layers are numbered from 1.
     */
    public Map<Integer, List<List<Double>>> getWeights() {
        return Maps.transformValues(allButTheFirstLayer(), neurons -> Objects.requireNonNull(neurons).stream()
                .map((Function<Neuron, List<Double>>) Neuron::getWeights).collect(Collectors.toList()));
    }

    public Map<Integer, List<List<Double>>> getAllWeights() {
        return Maps.transformValues(layeredNeurons, neurons -> Objects.requireNonNull(neurons).stream()
                .map((Function<Neuron, List<Double>>) Neuron::getWeights).collect(Collectors.toList()));
    }

    private void vetoNotEnoughLayers(List<Integer> layerSizes) {
        if (layerSizes == null || layerSizes.size() < MINIMUM_LAYER_SIZE) {
            throw new RuntimeException("Layer sizes must be greater than 1 (and non null)");
        }
    }

    public void setInput(List<Double> list) {
        List<Neuron> neuronsLayer1 = layeredNeurons.get(1);
        if (list.size() != neuronsLayer1.size()) {
            throw new RuntimeException(
                    String.format("Input size different than neurons in the 1st layer count%d / %d", list.size(), neuronsLayer1.size()));
        }
        for (int i = 0; i < list.size(); i++) {
            neuronsLayer1.get(i).setBias(list.get(i));
        }
    }

    public Map<Integer, List<Double>> getBiases() {
        return Maps.transformValues(allButTheFirstLayer(),
                neurons -> Objects.requireNonNull(neurons).stream().map(
                        (Function<Neuron, Double>) Neuron::getBias).collect(Collectors.toList()));
    }

    public Map<Integer, List<Double>> getBiasesAndInputs() {
        return Maps.transformValues(layeredNeurons,
                neurons -> Objects.requireNonNull(neurons).stream().map(
                        (Function<Neuron, Double>) Neuron::getBias).collect(Collectors.toList()));
    }

    private @NonNull Map<Integer, List<Neuron>> allButTheFirstLayer() {
        return Maps.filterKeys(layeredNeurons, layerNumber -> layerNumber != null && layerNumber != 1);
    }

    public List<Double> forwardPropagation() {
        return layeredNeurons.get(layeredNeurons.size()).stream().map(Neuron::getValue).collect(Collectors.toList());
    }

    public void train(Double[][] inputs, Double[][] expectedOutputs, int iterations, Double learningRate){
        train(inputs, expectedOutputs, iterations, learningRate, Integer.MAX_VALUE);
    }
    public void train(Double[][] inputs, Double[][] expectedOutputs, int iterations, Double learningRate, int batchSize) {
        if (inputs.length != expectedOutputs.length){
            throw new RuntimeException("Inputs and expectedOutput sizes must be equal!");
        }
        int sizeOf1Batch = Math.min(batchSize,inputs.length); // TODO: here we can replace the MAX_VALUE with user input

        int batchStartIndex = 0;

        for (int iter = 1; iter <= iterations; iter++) {
            LOGGER.info("Starting training for generation {} (inputs {} to {})", iter, batchStartIndex, batchStartIndex + sizeOf1Batch);
            Map<Integer, Map<Integer, List<Double>>> layerGradientMap = new HashMap<>();


            for(int inputNo = batchStartIndex; inputNo < batchStartIndex + sizeOf1Batch; inputNo++){
                // 1. choose input and expected output. TODO: add traversing larger inputs by sizeOf1Batch
                Double[] input = inputs[inputNo];
                Double[] expectedOutput = expectedOutputs[inputNo];
                LOGGER.debug("Training sample inputs: {}", Arrays.stream(input).map(Object::toString).collect(Collectors.joining(", ")));
                setInput(Arrays.asList(input));
                // helper map for current input
                Map<Integer, List<List<Double>>> partialGradientForLowerLayers = new HashMap<>();

                for (int currentLayerNo = layeredNeurons.size(); currentLayerNo >= FIRST_WEIGHTED_LAYER_NUMBER; currentLayerNo--) {

                    Map<Integer, List<Double>> currentLayersNeuronsGradientMap = safeGetGradientMapForLayer(layerGradientMap, currentLayerNo);

                    List<Neuron> currentLayer = layeredNeurons.get(currentLayerNo);

                    logOutputsAndErrors(expectedOutput, currentLayerNo, currentLayer);

                    // 2. calculate gradient
                    for (int neuronNumber = 0; neuronNumber < currentLayer.size(); neuronNumber++) {
                        // C - cost function (sum of squared residuals)
                        // Out - output of the neuron (basically f(x) where f = activation function)
                        // X - value (sum of inputs x weights + bias) coming into the neuron (or the x argument of the activation function)
                        Neuron neuron = currentLayer.get(neuronNumber);
                        // calculate dC/dOut = 2(Out - expectedOutput)  | also known as -2(observed-predicted) where observed=expectedOutput and predicted=Out
                        Double dC_by_dOut = lastLayer(currentLayerNo) ? 2 * (neuron.getValue() - expectedOutput[neuronNumber]) :
                                // but that only goes for the last layer. F
                                // or the next ones it's dC/dOutLast * dOutLast/dXLast * dXlast/dOutPreLast
                                // and so on, so in general we need to get from higher layer's partial gradients calculations
                                getPartialDerivativesFromNextLayer(neuronNumber, partialGradientForLowerLayers, currentLayerNo );
                        // dOut/dX where Out - output from neuron (transformationFunction(X)), X = the line function underneath, sum of the basic neuron outputs i*w + b
                        // is the derivative of the activation function with respect to x (for current value of x - so value without the activation function)
                        // generally it's activationFunction().getDerivativeValue(X)
                        // so using the chain rule dC/dX = dC/dOut * dOut/dX
                        Double dC_by_dX = dC_by_dOut * get_dOut_by_dX(neuron);
                        // calculate dX/dw for each weight (it's simply input form previous layer) (X = i*w + b) so dX/dw = i
                        // here i = input, but it's actually the output of the previous layer so we can rewrite it as dX/dw = OutL-1
                        // so the gradient of any single weight is dC/dw = dC/dOut * dOut/dX * dX/dw = dC/dX * dX/dw = dC/dX * OutL-1
                        List<Double> neuronsGradient = layeredNeurons.get(currentLayerNo - 1).stream()
                                .map(previousLayerNeuron -> dC_by_dX * previousLayerNeuron.getValue())
                                .collect(Collectors.toList());
                        // dX/db (in X = i*w + b bias is a constant so it's derivative is always 1)
                        // dC/db = dC/dOut * dOut/dX * dX/db = dC/dX * dX/db = dC/dX * 1 = dC/dX
                        neuronsGradient.add(dC_by_dX);
                        // 2.5 Sum the calculated gradient with the gradient from previous inputs (training examples)
                        List<Double> overallGradientForNeuronConnections = currentLayersNeuronsGradientMap.get(neuronNumber);
                        if (overallGradientForNeuronConnections == null) {
                            currentLayersNeuronsGradientMap.put(neuronNumber, neuronsGradient);
                        } else {
                            // we need to sum it with the gradient resulting from previous inputs (examples)
                            for (int paramNo = 0; paramNo < neuronsGradient.size(); paramNo++) {
                                overallGradientForNeuronConnections.set(paramNo,
                                                overallGradientForNeuronConnections.get(paramNo) + neuronsGradient.get(paramNo));
                            }
                        }

                        // the gradient of the lower layers starts with the following formula:
                        // dC/dOutLast * dOutLast/dXLast * dXlast/dOutPreLast
                        // so we need to make that value available to the lower layers.
                        // For simplicity, we store it in such a List(LayerNo, NeuronNo)
                        if ( currentLayerNo > FIRST_WEIGHTED_LAYER_NUMBER){ // it only makes sense if there are some lower layers that can  use it.
                            // for next layer (L-1) of neurons, we store the partial derivatives from this layer (L)
                            List<List<Double>> currentPartialGradient = partialGradientForLowerLayers.computeIfAbsent(currentLayerNo, k -> new ArrayList<>());
                            currentPartialGradient.add(
                                        // In L-1 (PreLast) it's: dC/dOutLast * dOutLast/dXLast * dXlast/dOutPreLast = dC/dX * dXlast/dOutPreLast
                                        // and if (XLast = w * OutPreLast + b)  then dXLast/dOutPreLast is just "w"
                                        // so when you plug that in to the above equation it's: dC/dX * weight
                                         neuron.getWeights().stream().map(w -> dC_by_dX * w).collect(Collectors.toList()));
                       }
                    }// for all the neurons in this layer
                }// end layers

            }// end batch
            batchStartIndex = batchStartIndex + sizeOf1Batch;
            if (batchStartIndex + sizeOf1Batch > inputs.length){
                batchStartIndex = 0;
            }

            // 3. apply gradient
            double gradientNormL2 = 0.0; // will be calculated only if necessary
            for (int currentLayerNo = layeredNeurons.size(); currentLayerNo >= FIRST_WEIGHTED_LAYER_NUMBER; currentLayerNo--) {
                List<Neuron> currentLayer = layeredNeurons.get(currentLayerNo);
                Map<Integer, List<Double>> gradientForNeurons = layerGradientMap.get(currentLayerNo);
                for (Map.Entry<Integer, List<Double>> gradients : gradientForNeurons.entrySet()) {
                    Integer neuronNo = gradients.getKey();
                    // The gradient is actually the average value of derivatives from all examples so (SUM d/dx) / N
                    // In previous iteration we just gathered the SUM, now it's time to do the / N part. (N=sizeOf1Batch)
                    List<Double> calculatedGradient = gradientForNeurons.get(neuronNo).stream()
                            .map(d -> d/sizeOf1Batch).collect(Collectors.toList());
                    currentLayer.get(neuronNo).applyGradient(calculatedGradient, learningRate);

                    gradientNormL2 += applyingGradientDebugging(calculatedGradient, currentLayerNo, neuronNo);
                }
            }

            if (isDebugEnabled()){
                LOGGER.debug("The L2 norm of the gradient is {}", String.format("%.06f", Math.sqrt(gradientNormL2)));
            }
            LOGGER.info("Finnished training for generation {}", iter);
        }// end iteration
    }

    private double applyingGradientDebugging(List<Double> calculatedGradient, int currentLayerNo, Integer neuronNo){
        Double gradientNormL2 = 0.0;
        if (isDebugEnabled()) {
            logDebugStrings(String.format("Calculated gradient for layer %d, neuron %d: ", currentLayerNo, neuronNo),
                    calculatedGradient.stream().map(Object::toString).collect(Collectors.joining(", ")));
            gradientNormL2 += calculateNormL2(calculatedGradient);
        }
        return gradientNormL2;
    }

    private boolean lastLayer(int currentLayer) {
        return layeredNeurons.size() == currentLayer;
    }

    private Double getPartialDerivativesFromNextLayer(int neuronNumber, Map<Integer, List<List<Double>>> partialGradientForLowerLayers, int currentLayerNo) {
        Double sum = 0.0;
        for (List<Double> partialGradientForLowerLayer : partialGradientForLowerLayers.get(currentLayerNo + 1)) {
            sum += partialGradientForLowerLayer.get(neuronNumber);
        }
        return sum;
    }

    private Map<Integer, List<Double>> safeGetGradientMapForLayer(Map<Integer, Map<Integer, List<Double>>> layerGradientMap, int currentLayer) {
        return layerGradientMap.computeIfAbsent(currentLayer, k -> new HashMap<>());
    }

    private Double get_dOut_by_dX(Neuron outputNeuron) {
        return outputNeuron.getActivationFunction().getDerivativeValue(outputNeuron.getValueWithoutActivationFunction());
    }

    private Double calculateNormL2(List<Double> calculatedGradient) {
        if (!isDebugEnabled())
            return 0.0;
        double sum = 0;
        for (Double aDouble : calculatedGradient) {
            sum += aDouble * aDouble;
        }
        return sum;
    }

    private void logOutputsAndErrors(Double[] expectedOutput, int currentLayerNo, List<Neuron> neuronsLayer) {
        if (isDebugEnabled() && lastLayer(currentLayerNo)) {
            StringBuilder outputBuilder = new StringBuilder();
            double squaredError = 0.0;
            for (int neuronNumber = 0; neuronNumber < neuronsLayer.size(); neuronNumber++) {
                Double neuronsValue = neuronsLayer.get(neuronNumber).getValue();
                Double difference = expectedOutput[neuronNumber] - neuronsValue;
                squaredError = squaredError + (difference * difference);
                outputBuilder.append(outputBuilder.length() == 0 ? "" : ", ").append(neuronsValue);
            }
            logDebugStrings("Calculated output: ", outputBuilder.toString());
            logDebugStrings("Expected output: ", Arrays.stream(expectedOutput).map(Object::toString).collect(Collectors.joining(", ")));
            logDebugStrings("Sum of squared errors: ", Double.toString(squaredError));
        }
    }

    private static boolean isDebugEnabled() {
        return LOGGER.isDebugEnabled();
    }


    private void logDebugStrings(String prefix, String variable) {
        LOGGER.debug(String.format("%s%s", prefix, variable));
    }
}
