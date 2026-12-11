package mattd;

import org.apache.commons.lang3.tuple.MutablePair;
import org.apache.commons.lang3.tuple.Pair;
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.Test;

import java.util.Arrays;
import java.util.Collections;
import java.util.List;

import static org.junit.jupiter.api.Assertions.assertEquals;

class NeuralNetworkDrugEfficiencyTutorialTest {


    /**
     * SCHEMATICS
     *                          Neuron 1
     *           b=-1.43 --->[ f(x) SoftAdd ]
     *            /                         \
     *        w=3.34                       w=-1.22
     *         /                               \            Neuron 3
     *  [input]                               b=2.61 ---> [ f(x) SoftAdd ]  => output
     *        \                                /
     *       w=-3.53                        w=-2.3
     *           \               Neuron 2   /
     *           b=0.57 --->[ f(x) SoftAdd ]
     *
     */
    @Test
    void testPerfectCase() {
        // given - a network with optimal parameters already set (to do this we need to dive deep into neuron creation)
        Neuron input = Neuron.NeuronBuilder.createInputNeuronWithValue(0.0);
        Neuron neuron1 = createNeuronUsingInputWeightAndBias(input, 3.34, -1.43);
        Neuron neuron2 = createNeuronUsingInputWeightAndBias(input, -3.53, 0.57);
        Neuron neuron3 = Neuron.NeuronBuilder.createNeuronWithInputsUsingActivationFunction(
                Arrays.asList(pair(neuron1, -1.22), pair(neuron2, -2.3)),
                2.61, Neuron.NeuronBuilder.TRANSPARENT_ACTIVATION_FUNCTION
        );
        //when
        input.setBias(0.0); //TODO: instead of setBias it should be "setValue" for input neurons - think of a better design

        //then
        assertEquals(0.0, neuron3.getValue(), 0.01) ;

        //when
        input.setBias(0.5); //TODO: instead of setBias it should be "setValue" for input neurons - think of a better design

        //then
        assertEquals(1.0, neuron3.getValue(), 0.01) ;


        //when
        input.setBias(1.0); //TODO: instead of setBias it should be "setValue" for input neurons - think of a better design

        //then
        assertEquals(0.0, neuron3.getValue(), 0.01) ;
    }

    @Test
    void testTrainingWhenLastLayersParametersNotOptimal() {
        // given - a network with mostly optimal parameters already set
        Neuron input = Neuron.NeuronBuilder.createInputNeuronWithValue(0.0);
        Neuron neuron1 = createNeuronUsingInputWeightAndBias(input, 2.74, 0.0);
        Neuron neuron2 = createNeuronUsingInputWeightAndBias(input, -1.13, 0.0);
        // except in the last layer
        Neuron neuron3 = Neuron.NeuronBuilder.createNeuronWithInputsUsingActivationFunction(
                Arrays.asList(pair(neuron1, 0.36), pair(neuron2, 0.63)),
                0.0, Neuron.NeuronBuilder.TRANSPARENT_ACTIVATION_FUNCTION
        );
        NeuralNetwork neuralNetwork = new NeuralNetwork(asList(input), Arrays.asList(neuron1, neuron2), asList(neuron3));

        // when
//        NeuralNetVisualizer neuralNetVisualizer = new NeuralNetVisualizer();
//        neuralNetVisualizer.visualize(neuralNetwork, 500);
        Double[][] inputs = {{0.0}, {0.5}, {1.0}};
        Double[][] expected = {{0.0}, {1.0}, {0.0}};
        neuralNetwork.train(inputs, expected, 2500, 0.1);


        //then
        neuralNetwork.setInput(Collections.singletonList(0.0));
        assertEquals(0.0, getValueAtEnd(neuralNetwork), 0.01);
        neuralNetwork.setInput(Collections.singletonList(0.5));
        assertEquals(1.0, getValueAtEnd(neuralNetwork), 0.01);
        neuralNetwork.setInput(Collections.singletonList(1.0));
        assertEquals(0.0, getValueAtEnd(neuralNetwork), 0.01);
        // and parameters should be as expected (in the SCHEMA)
        List<Double> weighsOfOnlyNeuronInLayer3 = neuralNetwork.getWeights().get(3).get(0);
        // here the example/tutorial calculated values that seem to be slightly off, hence the bigger delta/tolerance
        assertEquals(-1.22, weighsOfOnlyNeuronInLayer3.get(0), 0.01);
        assertEquals(-2.3, weighsOfOnlyNeuronInLayer3.get(1), 0.01);
        Double biasOfTheLastNeuron = neuralNetwork.getBiases().get(3).get(0);
        assertEquals(2.61, biasOfTheLastNeuron, 0.01);

//        neuralNetVisualizer.stopUpdates();
//        try {
//            Thread.sleep(10000);
//        } catch (InterruptedException e) {
//            throw new RuntimeException(e);
//        }
    }

    private static @NonNull Double getValueAtEnd(NeuralNetwork neuralNetwork) {
        return neuralNetwork.forwardPropagation().stream().findFirst().orElse(-200.0);
    }

    private static Pair<Neuron, Double> pair(Neuron neuron1, double weight) {
        return new MutablePair<>(neuron1, weight);
    }

    private static @NonNull Neuron createNeuronUsingInputWeightAndBias(Neuron input, double weight, double bias) {
        return Neuron.NeuronBuilder.createNeuronWithInputsUsingActivationFunction(
                Collections.singletonList(pair(input, weight)),
                bias,
                Neuron.NeuronBuilder.SOFTPLUS_FUNCTION);
    }

    private static @NonNull List<Neuron> asList(Neuron input) {
        return Collections.singletonList(input);
    }
}