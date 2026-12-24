package com.medvision.common.messaging;

import com.medvision.common.events.Events;
import org.springframework.amqp.core.Binding;
import org.springframework.amqp.core.BindingBuilder;
import org.springframework.amqp.core.Declarables;
import org.springframework.amqp.core.DirectExchange;
import org.springframework.amqp.core.Queue;
import org.springframework.amqp.core.QueueBuilder;
import org.springframework.amqp.core.TopicExchange;

import java.util.ArrayList;
import java.util.List;

/** Construit une file durable liée à l'exchange métier, avec sa dead-letter queue (*.dlq). */
public final class RabbitTopology {
    private RabbitTopology() {
    }

    public static Declarables queues(String... queueAndRoutingKey) {
        List<org.springframework.amqp.core.Declarable> d = new ArrayList<>();
        TopicExchange exchange = new TopicExchange(Events.EXCHANGE, true, false);
        DirectExchange dlx = new DirectExchange(Events.DLX, true, false);
        d.add(exchange);
        d.add(dlx);
        for (int i = 0; i < queueAndRoutingKey.length; i += 2) {
            String queue = queueAndRoutingKey[i], key = queueAndRoutingKey[i + 1];
            Queue q = QueueBuilder.durable(queue).deadLetterExchange(Events.DLX).deadLetterRoutingKey(queue + ".dlq").build();
            Queue dlq = QueueBuilder.durable(queue + ".dlq").build();
            Binding b = BindingBuilder.bind(q).to(exchange).with(key);
            Binding bd = BindingBuilder.bind(dlq).to(dlx).with(queue + ".dlq");
            d.add(q); d.add(dlq); d.add(b); d.add(bd);
        }
        return new Declarables(d);
    }
}
