package mattd;

import org.junit.jupiter.api.Disabled;
import org.junit.jupiter.api.Test;

import java.util.Arrays;

public class NeuralNetVisualizerTest {

    @Test
    @Disabled
    void basicNetworkDisplay() throws InterruptedException {
        // given
        NeuralNetwork nn = new NeuralNetwork(Arrays.asList(4, 8, 6, 4));

        // when
        NeuralNetVisualizer neuralNetVisualizer = new NeuralNetVisualizer();
        neuralNetVisualizer.visualize(nn, 500);

        for (int i = 0; i < 20; i++) {
            Thread.sleep(200);
            System.out.println("Putting new input: "+i);
            nn.setInput(Arrays.asList(Math.random(),Math.random(),Math.random(),Math.random()));
        }
        neuralNetVisualizer.stopUpdates();

        //then
        // well - it depends on what do we want to do... (not sure yet) - for now just check it visually
    }
}
