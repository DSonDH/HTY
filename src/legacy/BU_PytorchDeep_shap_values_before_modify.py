
    def shap_values(
        self, X, ranked_outputs=None, output_rank_order="max", check_additivity=True
    ):
        # X.shape : 1, 49 (lagging), 21(num_features)
        import torch

        # X ~ self.model_input
        # X_data ~ self.data

        # check if we have multiple inputs
        if not self.multi_input:
            assert not isinstance(X, list), "Expected a single tensor model input!"
            X = [X]
        else:
            assert isinstance(X, list), "Expected a list of model inputs!"

        X = [x.detach().to(self.device) for x in X]

        model_output_values = None

        if ranked_outputs is not None and self.multi_output:
            with torch.no_grad():
                model_output_values = self.model(*X)
            # rank and determine the model outputs that we will explain
            if output_rank_order == "max":
                _, model_output_ranks = torch.sort(model_output_values, descending=True)
            elif output_rank_order == "min":
                _, model_output_ranks = torch.sort(
                    model_output_values, descending=False
                )
            elif output_rank_order == "max_abs":
                _, model_output_ranks = torch.sort(
                    torch.abs(model_output_values), descending=True
                )
            else:
                emsg = "output_rank_order must be max, min, or max_abs!"
                raise ValueError(emsg)
            model_output_ranks = model_output_ranks[:, :ranked_outputs]
        else:
            model_output_ranks = (
                torch.ones((X[0].shape[0], self.num_outputs)).int()
                * torch.arange(0, self.num_outputs).int()
            )
            # FIXME: self.num_outputs :  48

        # add the gradient handles
        handles = self.add_handles(self.model, add_interim_values, deeplift_grad)
        if self.interim:
            self.add_target_handle(self.layer)

        # compute the attributions
        output_phis = []
        for i in range(model_output_ranks.shape[1]):
            phis = []
            if self.interim:
                for k in range(len(self.interim_inputs_shape)):
                    phis.append(
                        np.zeros((X[0].shape[0],) + self.interim_inputs_shape[k][1:])
                    )
            else:
                for k in range(len(X)):
                    phis.append(np.zeros(X[k].shape))

            for j in range(X[0].shape[0]):  # batch 크기를 뽑으려는듯
                # tile the inputs to line up with the background data samples
                # FIXME: data가 도대체 어떻게 쓰이는지 파악해야함!
                # shap value 계산시 넣은 데이터 길이 인덱스에 맞는 data를 가져와서 뭘 어쩌려고?
                # i는 0 ~ 23 까지 24개 (예측시간만큼)
                # j는 실질적으로 0밖에 못가짐 X = [1(dummy), 49(lag len), 21j(num_features)]
                # t는 shap_values argument로 들어오는 샘플 갯수만큼

                # TODO: FIXME: t가 0제외 1이상일 때, X[0]이랑 모양이 다른 경우
                # 이를 일괄 처리할 방법이 필요함

                # background갯수만큼 multi-input data를 복사
                tiled_X = [
                    X[t][j : j + 1].repeat(
                        (self.data[t].shape[0],)
                        + tuple([1 for k in range(len(X[t].shape) - 1)])
                    )
                    for t in range(len(X))  # multiple input인 경우 input 종류별로 처리
                ]  # [len_X, 100, 49, 21]
                # ==> lenX x init할때 주어진 데이터 갯수 x len_lagging x num_features

                # TODO:FIXME: joint_x해서 어떻게 쓰는거지? 입력자료 크기가 달라질텐데
                joint_x = [
                    torch.cat((tiled_X[t], self.data[t]), dim=0) for t in range(len(X))
                ]
                # X instance 번호별로 init시 데이터 갯수만큼 복사하고
                # 거기에 init에 준 background data에서 X instance 번호별로 뽑아서 합침

                # run attribution computation graph
                feature_ind = model_output_ranks[j, i]


                # self.gradient 내부에서 joint_x는 inputs가 되어
                # X = [x.requires_grad_() for x in inputs] 로 처리되고
                # infer = model(*X)로 처리됨
                # TODO:FIXME: 근데 Tensors of floating point만 지원하므로, boolean인 accessory는 따로
                # 처리가 되어야 함.
                # 따라서 이 스크립트에서 예외처리해서 accessory를 넣어야함.
                # 근데 __init__에서는 됬느데 왜 여기서는 지원이 안될까 ...

                sample_phis = self.gradient(feature_ind, joint_x)
                # assign the attributions to the right part of the output arrays
                if self.interim:
                    sample_phis, output = sample_phis
                    x, data = [], []
                    for k in range(len(output)):
                        x_temp, data_temp = np.split(output[k], 2)
                        x.append(x_temp)
                        data.append(data_temp)
                    for t in range(len(self.interim_inputs_shape)):
                        phis[t][j] = (
                            sample_phis[t][self.data[t].shape[0] :] * (x[t] - data[t])
                        ).mean(0)
                else:
                    for t in range(len(X)):
                        phis[t][j] = (
                            (
                                torch.from_numpy(
                                    sample_phis[t][self.data[t].shape[0] :]
                                ).to(self.device)
                                * (X[t][j : j + 1] - self.data[t])
                            )
                            .cpu()
                            .detach()
                            .numpy()
                            .mean(0)
                        )

            output_phis.append(phis[0] if not self.multi_input else phis)

        # cleanup; remove all gradient handles
        for handle in handles:
            handle.remove()
        self.remove_attributes(self.model)
        if self.interim:
            self.target_handle.remove()

        # check that the SHAP values sum up to the model output
        if check_additivity:
            if model_output_values is None:
                with torch.no_grad():
                    model_output_values = self.model(*X)

            _check_additivity(self, model_output_values.cpu(), output_phis)

        if isinstance(output_phis, list):
            # in this case we have multiple inputs and potentially multiple outputs
            if isinstance(output_phis[0], list):
                output_phis = [
                    np.stack([phi[i] for phi in output_phis], axis=-1)
                    for i in range(len(output_phis[0]))
                ]
            # multiple outputs case
            else:
                output_phis = np.stack(output_phis, axis=-1)
                
        if ranked_outputs is not None:
            return output_phis, model_output_ranks
        else:
            return output_phis
