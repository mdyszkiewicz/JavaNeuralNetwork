package mattd;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

public class NeuralNetVisualizerTest {

    @Test
    @Disabled
    void basicNetworkDisplay() {
        // given
        NeuralNetwork nn = new NeuralNetwork(Arrays.asList(4, 4, 3, 2));

        // when
        new NeuralNetVisualizer().visualize(nn,30);

        //then
        // well - it depends on what do we want to do... (not sure yet) - for now just check it visually
    }
}
