package mattd;

import org.graphstream.graph.Graph;
import org.graphstream.graph.Node;
import org.graphstream.graph.implementations.SingleGraph;
import org.graphstream.ui.view.util.GraphMetrics;
import org.jspecify.annotations.NonNull;

import java.util.List;
import java.util.Map;

public class NeuralNetVisualizer {

    public void visualize(NeuralNetwork neuralNetwork, int showForSeconds){

        Graph graph = new SingleGraph("Neural Network");
        boolean atLeasOneLayerDone = false;
        int assumedHeight = 1024;
        graph.setAttribute("ui.stylesheet", "node { text-background-mode: rounded-box; text-background-color: gray; }");
        //graph.setAttribute("ui.stylesheet", "url('file:///somewhere/on/my/disk/stylehsheet')");
        for (Map.Entry<Integer, List<Double>> entry : neuralNetwork.getBiases().entrySet()){
            int currentNeuronNo=0;
            for (Double bias : entry.getValue()) {
                Integer currentLayerNo = entry.getKey();
                String currentNodeLabel = createNodeLabel(currentLayerNo, currentNeuronNo);
                Node node = graph.addNode(currentNodeLabel);
                node.setAttribute("xy", currentLayerNo*200, (entry.getValue().size()-currentNeuronNo)*Math.round(assumedHeight/(entry.getValue().size()+1)));
                node.setAttribute("ui.label", currentNodeLabel);
                if (atLeasOneLayerDone){
                    int j=0;
                    int prevLayerNo = currentLayerNo - 1;
                    for (Double prevNeuronBiases : neuralNetwork.getBiases().get(prevLayerNo)){
                        String previousLayerNodeLabel = createNodeLabel(prevLayerNo, j++);
                        graph.addEdge(currentNodeLabel+"-"+previousLayerNodeLabel, currentNodeLabel, previousLayerNodeLabel);
                    }
                }
                currentNeuronNo++;
            }

            atLeasOneLayerDone = true;
        }

        if (showForSeconds!=0){
            System.setProperty("org.graphstream.ui", "swing");
            graph.display(false);
            try {
                Thread.sleep(showForSeconds*1000);
            } catch (InterruptedException e) {
                throw new RuntimeException(e);
            }
        }
    }

    private static @NonNull String createNodeLabel(int layerNo, int nodeNo) {
        return new StringBuilder().append("L").append(layerNo).append(",N").append(nodeNo).toString();
    }


}


