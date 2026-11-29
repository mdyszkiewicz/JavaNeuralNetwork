package mattd;


import org.apache.commons.lang3.tuple.Pair;

import java.util.Collections;
import java.util.List;
import java.util.function.Function;
import java.util.stream.Collectors;
import java.util.stream.DoubleStream;
import java.util.stream.Stream;

public class Neuron {
    private final List<Pair<Neuron, Double>> weightedInputs;
    private Double bias;
    private final ActivationFunction activationFunction;

    Neuron(List<Pair<Neuron, Double>> weightedInputs, Double bias, ActivationFunction activationFunction) {
        this.weightedInputs = weightedInputs;
        this.bias = bias;
        this.activationFunction = activationFunction; // no other implementations yet
    }


    public Double getValue() {
        return activationFunction.apply(getValueWithoutActivationFunction());
    }

    public double getValueWithoutActivationFunction() {
        return weightedInputs.stream()
                .map(weightedNeuron -> weightedNeuron.getRight() * weightedNeuron.getLeft().getValue())
                .reduce(Double::sum).orElse(0.0) + getBias();
    }

    public Double getBias() {
        return bias;
    }

    public List<Double> getWeights() {
        return weightedInputs.stream().map(Pair::getValue).collect(Collectors.toList());
    }

    public ActivationFunction getActivationFunction() {
        return activationFunction;
    }

    public void setBias(Double bias) {
        this.bias = bias;
    }

    public void applyGradient(List<Double> gradient, Double learningRate) {
        for (int i = 0; i < gradient.size() - 1; i++) {
            Pair<Neuron, Double> ithConnection = weightedInputs.get(i);
            ithConnection.setValue(ithConnection.getValue() - gradient.get(i) * learningRate);
        }
        bias = bias - gradient.get(gradient.size() - 1) * learningRate;
    }

    public static class NeuronBuilder {

        public static final ActivationFunction SIGMOID_FUNCTION = new SigmoidFunction();
        public static final ActivationFunction SOFTPLUS_FUNCTION = new SoftPlusFunction();
        public static final ActivationFunction DEFAULT_ACTIVATION_FUNCTION = SIGMOID_FUNCTION;
        public static final ActivationFunction TRANSPARENT_ACTIVATION_FUNCTION = new TransparentValue();

        public static Neuron createNeuronWithInputs(List<Pair<Neuron, Double>> weightedInputs, Double bias) {
            return createNeuronWithInputsUsingActivationFunction(weightedInputs, bias, DEFAULT_ACTIVATION_FUNCTION);
        }

        public static Neuron createNeuronWithInputsUsingActivationFunction(List<Pair<Neuron, Double>> weightedInputs, Double bias, ActivationFunction activationFunction) {
            return new Neuron(weightedInputs, bias, activationFunction);
        }

        /**
         * This is the "input neuron" for holding the input value.
         * @param value - input value
         * @return the input neuron
         */
        public static Neuron createInputNeuronWithValue(Double value) {
            // it has no other inputs - so it's inputs is empty (list) and it passes the value only (without changes - using the transparent function)
            return createNeuronWithInputsUsingActivationFunction(Collections.emptyList(), value, TRANSPARENT_ACTIVATION_FUNCTION);
        }

    }


    public interface ActivationFunction extends Function<Double, Double> {
        Double getDerivativeValue(Double argument);
    }


    public static class SigmoidFunction implements ActivationFunction {
        @Override
        public Double apply(Double value) {
            return 1 / (1 + Math.exp(-value));
        }

        @Override
        public Double getDerivativeValue(Double argument) {
            return apply(argument) * (1 - apply(argument));
        }
    }

    public static class SoftPlusFunction implements ActivationFunction {
        @Override
        public Double apply(Double value) {
            return Math.log(1+Math.exp(value));
        }

        @Override
        public Double getDerivativeValue(Double argument) {
            return 1 / (1 + Math.exp(-argument));
        }
    }
    public static class TransparentValue implements ActivationFunction {
        @Override
        public Double apply(Double value) {
            return value;
        }
        @Override
        public Double getDerivativeValue(Double argument) {
            return 1.0;
        }
    }
}
