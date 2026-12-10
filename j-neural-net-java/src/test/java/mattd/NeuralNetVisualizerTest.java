package mattd;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

public class NeuralNetVisualizerTest {

    @Test
//    @Disabled
    void basicNetworkDisplay() {
        // given
        NeuralNetwork nn = new NeuralNetwork(Arrays.asList(4, 8, 6, 4));

        // when
        new NeuralNetVisualizer().visualize(nn,10);

        //then
        // well - it depends on what do we want to do... (not sure yet) - for now just check it visually
    }
}
