package mattd;

import org.graphstream.graph.Edge;
import org.graphstream.graph.Graph;
import org.graphstream.graph.Node;
import org.graphstream.graph.implementations.SingleGraph;
import org.jspecify.annotations.NonNull;

import java.util.List;
import java.util.Map;

public class NeuralNetVisualizer {

    public static final int MIN_GRAY_VALUE_STIL_OK_FOR_BLACK_TEXT = 117;
    public static final int GRAY_LIMIT_BARELY_VISIBLE_ON_WHITE_BACKROUND = 211;

    public void visualize(NeuralNetwork neuralNetwork, int showForSeconds){

        Graph graph = new SingleGraph("Neural Network");
        boolean atLeasOneLayerDone = false;
        int assumedHeight = 1024;
        graph.setAttribute("ui.stylesheet", "node { text-background-mode: rounded-box; text-background-color: gray; }");
        //graph.setAttribute("ui.stylesheet", "url('file:///somewhere/on/my/disk/stylehsheet')");
        for (Map.Entry<Integer, List<Double>> entry : neuralNetwork.getBiases().entrySet()){
            int currentNeuronNo=0;
            Double maxBiasInThisLayer = entry.getValue().stream().max(Double::compare).orElse(100.);

            for (Double bias : entry.getValue()) {
                Integer currentLayerNo = entry.getKey();
                String currentNodeLabel = createNodeLabel(currentLayerNo, currentNeuronNo);
                Node node = graph.addNode(currentNodeLabel);
                node.setAttribute("xy", currentLayerNo*200, (entry.getValue().size()-currentNeuronNo)*Math.round(assumedHeight/(entry.getValue().size()+1)));
                node.setAttribute("ui.label", currentNodeLabel);
                node.setAttribute("ui.style", "text-background-color: #" + getHtmlColor(bias, maxBiasInThisLayer, false) + ";");
                if (atLeasOneLayerDone){
                    List<List<Double>> weightsInCurrentLayer = neuralNetwork.getWeights().get(currentLayerNo);
                    Double maxWeightInThisLayer = weightsInCurrentLayer.stream()
                            .map(l -> l.stream().max(Double::compare).orElse(100.))
                            .max(Double::compare).orElse(100.);
                    int prevLayerNeuronConnection=0;
                    int prevLayerNo = currentLayerNo - 1;
                    for (Double weight : weightsInCurrentLayer.get(currentNeuronNo)){
                        String previousLayerNodeLabel = createNodeLabel(prevLayerNo, prevLayerNeuronConnection++);
                        Edge edge = graph.addEdge(currentNodeLabel + "-" + previousLayerNodeLabel, currentNodeLabel, previousLayerNodeLabel);
                        edge.setAttribute("ui.style", "fill-color: #" + getHtmlColor(weight, maxWeightInThisLayer, true)+";");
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



    private static @NonNull String getHtmlColor(Double currentValue, Double maxValue, boolean dark) {
        double scaled = dark? GRAY_LIMIT_BARELY_VISIBLE_ON_WHITE_BACKROUND * currentValue / maxValue : MIN_GRAY_VALUE_STIL_OK_FOR_BLACK_TEXT + (currentValue / maxValue * (255 - MIN_GRAY_VALUE_STIL_OK_FOR_BLACK_TEXT));
        String shade = String.format("%02x", Math.toIntExact(Math.round(scaled)));
        return  shade + shade + shade;
    }

    private static @NonNull String createNodeLabel(int layerNo, int nodeNo) {
        return new StringBuilder().append("L").append(layerNo).append(",N").append(nodeNo).toString();
    }


}


