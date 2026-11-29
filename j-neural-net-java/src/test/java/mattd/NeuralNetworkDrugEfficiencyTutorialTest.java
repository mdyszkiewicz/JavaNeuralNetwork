package mattd;

import org.apache.commons.lang3.tuple.Pair;
import org.jspecify.annotations.NonNull;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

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
        // given - a network with perfect parameters already set (to do this we need to dive deep into neuron creation)
        Neuron input = Neuron.NeuronBuilder.createInputNeuronWithValue(0.0);
        Neuron neuron1 = createNeuronUsingInputWeightAndBias(input, 3.34, -1.43);
        Neuron neuron2 = createNeuronUsingInputWeightAndBias(input, -3.53, 0.57);
        Neuron neuron3 = Neuron.NeuronBuilder.createNeuronWithInputsUsingActivationFunction(
                Arrays.asList(Pair.of(neuron1, -1.22), Pair.of(neuron2, -2.3)),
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

    private static @NonNull Neuron createNeuronUsingInputWeightAndBias(Neuron input, double weight, double bias) {
        return Neuron.NeuronBuilder.createNeuronWithInputsUsingActivationFunction(Arrays.asList(Pair.of(input, weight)), bias, Neuron.NeuronBuilder.SOFTPLUS_FUNCTION);
    }
}